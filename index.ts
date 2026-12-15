/**
 * Command Code provider for pi (forked from CommandCodeAI/pi-commandcode-provider).
 *
 * Key improvements over upstream:
 * - Non-blocking startup with persisted model catalog via pi's native
 *   `refreshModels` + `models-store.json`, with a lightweight TUI notice if
 *   background refresh fails while offline.
 * - Automatic metadata enrichment from pi's built-in model catalog
 *   (`thinkingLevelMap`, vision `input`, `reasoning`, `promptCache`)
 *   so models expose `xhigh`/`max` without manual `models.json` overrides.
 *   `maxTokens`/`contextWindow` are only inherited from first-party provider
 *   entries: aggregator entries (e.g. OpenRouter's ~90%-of-window output cap)
 *   do not reflect the upstream model's real output limit, and Command Code's
 *   gateway rejects requests above that limit with HTTP 400.
 * - OpenAI-compatible protocol preferred for multi-endpoint non-Claude models
 *   (`claude-*` -> `/messages`, `gpt-*` -> `/responses`, others -> `/chat/completions`).
 * - Built-in registration of Command Code's TypeSafe Jev decision models
 *   (`typesafe/jev`, `typesafe/jev-1.14.0`) on `/provider/v1/systemone`.
 */

import { readFileSync } from "node:fs";
import { homedir } from "node:os";
import { join } from "node:path";
import {
	createProvider,
	envApiKeyAuth,
	type Api,
	type ClassifierModel,
	type Model,
	type Provider,
	type ProviderClassifier,
	type ProviderEnv,
} from "@earendil-works/pi-ai";
// pi resolves bundled pi-ai imports for installed extensions by name, and only
// the root, /compat, /oauth and /providers/all are mapped.
import { anthropicMessagesApi, openAICompletionsApi, openAIResponsesApi } from "@earendil-works/pi-ai/compat";
import { builtinProviders, getBuiltinModels, getBuiltinProviders } from "@earendil-works/pi-ai/providers/all";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";

const PROVIDER_ID = "command-code";
const PROVIDER_NAME = "Command Code";
// The Anthropic SDK appends /v1/messages to the base URL. The OpenAI SDKs
// append /chat/completions and /responses. System One appends /systemone.
const BASE_URL = "https://api.commandcode.ai/provider";
const OPENAI_BASE_URL = `${BASE_URL}/v1`;
const MODELS_URL = `${OPENAI_BASE_URL}/models`;
const MODELS_TIMEOUT_MS = 10_000;
const COLD_START_TIMEOUT_MS = 3_000;

const ZDR_HEADER = "x-cmd-zdr";
const ZDR_ENV = "CMD_ZDR";
const MODELS_URL_ENV = "CMD_MODELS_URL";

const NO_COST = { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 };
const FALLBACK_MAX_TOKENS = 32_768;
const FALLBACK_CONTEXT_WINDOW = 131_072;

/**
 * One entry from /provider/v1/models.
 */
export interface CommandCodeModelListItem {
	id: string;
	name?: string;
	context_length?: number;
	supported_endpoints?: string[];
	pricing?: { input?: number; output?: number; cache_read?: number; cache_write?: number };
	max_output_tokens?: number;
	modalities?: { input?: string[] };
	reasoning?: boolean;
}

/**
 * Capability defaults per model family, used as fallback when neither /models
 * nor pi's built-in catalog provides them.
 */
const FAMILIES: { match: RegExp; reasoning: boolean; vision: boolean }[] = [
	{ match: /^claude-/, reasoning: true, vision: true },
	{ match: /^gpt-/, reasoning: true, vision: true },
	{ match: /^google\//, reasoning: true, vision: true },
];

/**
 * Claude models from Opus 4.6, Sonnet 4.6 and Fable 5 onward reject
 * `thinking: {type: "enabled"}` and require `{type: "adaptive"}` with
 * `output_config.effort`.
 */
const ADAPTIVE_THINKING = /(opus[-.](4[-.]6|4[-.]7|4[-.]8|5)|sonnet[-.](4[-.]6|5)|fable[-.]5|mythos[-.]5)/;

/**
 * Command Code's TypeSafe Jev decision models. They are served on
 * POST /provider/v1/systemone and are intentionally omitted from /provider/v1/models.
 * Note: Jev has no ZDR upstream (sending x-cmd-zdr: 1 returns 422), so no ZDR
 * header is ever attached to these models.
 */
export const JEV_CLASSIFIER_MODELS: readonly ClassifierModel<"typesafe-system-one">[] = [
	{
		type: "classifier",
		id: "typesafe/jev",
		name: "Jev (Command Code)",
		api: "typesafe-system-one",
		provider: PROVIDER_ID,
		baseUrl: OPENAI_BASE_URL,
		input: ["text"],
		cost: { input: 0.042, output: 0, cacheRead: 0, cacheWrite: 0 },
		contextWindow: 32_768,
	},
	{
		type: "classifier",
		id: "typesafe/jev-1.14.0",
		name: "Jev 1.14.0 (Command Code)",
		api: "typesafe-system-one",
		provider: PROVIDER_ID,
		baseUrl: OPENAI_BASE_URL,
		input: ["text"],
		cost: { input: 0.042, output: 0, cacheRead: 0, cacheWrite: 0 },
		contextWindow: 32_768,
	},
];

/**
 * Preferred provider ordering when matching Command Code IDs against pi's
 * built-in model catalog. First-party providers win ties over aggregators.
 */
const BUILTIN_PROVIDER_PRIORITY: readonly string[] = [
	"anthropic",
	"openai",
	"google",
	"deepseek",
	"xai",
	"meta",
	"moonshotai",
	"minimax",
	"zai",
	"xiaomi",
	"mistral",
	"openrouter",
	"opencode",
	"opencode-go",
	"baseten",
	"fireworks",
	"huggingface",
];

/**
 * Providers that publish the models themselves (the first-party section of
 * BUILTIN_PROVIDER_PRIORITY, plus official regional arms). Only entries from
 * these providers may supply numeric limits (`maxTokens`, `contextWindow`):
 * aggregators such as OpenRouter/OpenCode report route-level caps (e.g.
 * 943718 = ~90% of a 1M window for deepseek-v4.1-flash), which the Command
 * Code gateway rejects when pi sends them as `max_tokens`.
 */
const FIRST_PARTY_PROVIDERS = new Set<string>([
	...BUILTIN_PROVIDER_PRIORITY.slice(0, 11),
	"moonshotai-cn",
	"minimax-cn",
	"kimi-coding",
]);

interface BuiltinEntry {
	hasThinkingLevelMap: number; // 0 = present (preferred), 1 = absent
	providerRank: number;
	model: Model<Api>;
}

interface BuiltinIndex {
	exact: Map<string, BuiltinEntry>;
	bare: Map<string, BuiltinEntry>;
}

let cachedBuiltinIndex: BuiltinIndex | undefined;

function normalizeId(id: string): string {
	return id.toLowerCase().trim();
}

function stripVendorPrefix(id: string): string {
	const slash = id.lastIndexOf("/");
	return slash >= 0 ? id.slice(slash + 1) : id;
}

function stripVariantSuffix(id: string): string {
	return id
		.replace(/:(free|batch|tee|exacto|extended|nitro|floor)$/u, "")
		.replace(/-(fast|ultrafast|ultra-fast|highspeed|contributor|spot|preview|paid)$/u, "");
}

/**
 * Strip a `-v<major>[.<minor>...]` version segment so Command Code ids alias
 * to pi's first-party ids: `deepseek-v4.1-flash` -> `deepseek-flash`,
 * `deepseek-v4-flash` -> `deepseek-flash`.
 */
function stripVersionSegment(id: string): string {
	return id.replace(/-v\d+(?:\.\d+)*?(?=-|$)/u, "");
}

function isBetterEntry(candidate: BuiltinEntry, existing: BuiltinEntry | undefined): boolean {
	if (!existing) return true;
	if (candidate.hasThinkingLevelMap !== existing.hasThinkingLevelMap) {
		return candidate.hasThinkingLevelMap < existing.hasThinkingLevelMap;
	}
	return candidate.providerRank < existing.providerRank;
}

function getBuiltinIndex(): BuiltinIndex {
	if (cachedBuiltinIndex) return cachedBuiltinIndex;

	const rankMap = new Map<string, number>();
	BUILTIN_PROVIDER_PRIORITY.forEach((provider, index) => rankMap.set(provider, index));

	const exact = new Map<string, BuiltinEntry>();
	const bare = new Map<string, BuiltinEntry>();

	for (const provider of getBuiltinProviders()) {
		const providerRank = rankMap.get(provider) ?? 100;
		for (const model of getBuiltinModels(provider)) {
			if (!model.id || model.id.startsWith("~")) continue;
			const entry: BuiltinEntry = {
				hasThinkingLevelMap: model.thinkingLevelMap ? 0 : 1,
				providerRank,
				model: model as Model<Api>,
			};
			const exactKey = normalizeId(model.id);
			if (isBetterEntry(entry, exact.get(exactKey))) {
				exact.set(exactKey, entry);
			}
			const bareKey = normalizeId(stripVendorPrefix(model.id));
			if (isBetterEntry(entry, bare.get(bareKey))) {
				bare.set(bareKey, entry);
			}
		}
	}

	cachedBuiltinIndex = { exact, bare };
	return cachedBuiltinIndex;
}

interface BuiltinCandidate {
	tier: number;
	entry: BuiltinEntry;
}

function collectBuiltinCandidates(id: string): BuiltinCandidate[] {
	const index = getBuiltinIndex();
	const exactKey = normalizeId(id);
	const bareKey = normalizeId(stripVendorPrefix(id));
	const exactBaseKey = stripVariantSuffix(exactKey);
	const bareBaseKey = stripVariantSuffix(bareKey);
	const exactAliasKey = stripVersionSegment(exactBaseKey);
	const bareAliasKey = stripVersionSegment(bareBaseKey);

	const candidates: BuiltinCandidate[] = [];
	const push = (tier: number, entry: BuiltinEntry | undefined) => {
		if (entry) candidates.push({ tier, entry });
	};
	push(0, index.exact.get(exactKey));
	push(1, index.bare.get(bareKey));
	if (exactBaseKey !== exactKey) push(2, index.exact.get(exactBaseKey));
	if (bareBaseKey !== bareKey) push(3, index.bare.get(bareBaseKey));
	if (exactAliasKey !== exactBaseKey) push(4, index.exact.get(exactAliasKey));
	if (bareAliasKey !== bareBaseKey) push(5, index.bare.get(bareAliasKey));
	return candidates;
}

/**
 * Find the best matching model in pi's built-in catalog for a Command Code model ID.
 * Entries with a `thinkingLevelMap` are always preferred over entries without one.
 */
export function resolveBuiltinModel(id: string): Model<Api> | undefined {
	let best: { hasTlm: number; tier: number; rank: number; model: Model<Api> } | undefined;
	for (const { tier, entry } of collectBuiltinCandidates(id)) {
		const candidate = {
			hasTlm: entry.hasThinkingLevelMap,
			tier,
			rank: entry.providerRank,
			model: entry.model,
		};
		if (
			!best ||
			candidate.hasTlm < best.hasTlm ||
			(candidate.hasTlm === best.hasTlm && candidate.tier < best.tier) ||
			(candidate.hasTlm === best.hasTlm && candidate.tier === best.tier && candidate.rank < best.rank)
		) {
			best = candidate;
		}
	}
	return best?.model;
}

/**
 * Find the best first-party (model-owner) built-in entry for numeric limits.
 * Aggregator entries are excluded because their `maxTokens` reflects the
 * aggregator's routing cap, not the upstream model's output limit; pi would
 * send that inflated value as `max_tokens` and Command Code would reject it.
 */
export function resolveFirstPartyBuiltinModel(id: string): Model<Api> | undefined {
	let best: { tier: number; rank: number; model: Model<Api> } | undefined;
	for (const { tier, entry } of collectBuiltinCandidates(id)) {
		if (!FIRST_PARTY_PROVIDERS.has(entry.model.provider)) continue;
		const candidate = { tier, rank: entry.providerRank, model: entry.model };
		if (!best || candidate.rank < best.rank || (candidate.rank === best.rank && candidate.tier < best.tier)) {
			best = candidate;
		}
	}
	return best?.model;
}

function envValue(name: string, env?: ProviderEnv): string | undefined {
	return env?.[name] || (typeof process !== "undefined" ? process.env[name] : undefined) || undefined;
}

/**
 * Pick the wire protocol for a Command Code model:
 * - Claude models -> `/messages` (`anthropic-messages`)
 * - GPT models -> `/responses` (`openai-responses`)
 * - All other models -> prefer `/chat/completions` (`openai-completions`),
 *   falling back to `/responses` or `/messages` only when `/chat/completions` is absent.
 */
export function pickApi(item: CommandCodeModelListItem): Api | undefined {
	const endpoints = item.supported_endpoints ?? [];
	if (item.id.startsWith("claude-") && endpoints.includes("/messages")) {
		return "anthropic-messages";
	}
	if (item.id.startsWith("gpt-") && endpoints.includes("/responses")) {
		return "openai-responses";
	}
	if (endpoints.includes("/chat/completions")) {
		return "openai-completions";
	}
	if (endpoints.includes("/responses")) {
		return "openai-responses";
	}
	if (endpoints.includes("/messages")) {
		return "anthropic-messages";
	}
	return undefined;
}

function buildCompat(api: Api, id: string, builtin: Model<Api> | undefined): Model<Api>["compat"] {
	if (api === "openai-completions") {
		// Several upstreams behind Command Code reject the `developer` role that pi
		// sends to reasoning models. Every upstream accepts `system`.
		const compat: Record<string, unknown> = {
			supportsDeveloperRole: false,
			maxTokensField: "max_tokens",
		};
		// Preserve reasoning-content replay requirement for models like DeepSeek/Kimi
		// when matched against an OpenAI Completions built-in entry.
		if (builtin?.api === "openai-completions" && builtin.compat) {
			const bc = builtin.compat as Record<string, unknown>;
			if (bc.requiresReasoningContentOnAssistantMessages === true) {
				compat.requiresReasoningContentOnAssistantMessages = true;
			}
		}
		return compat as Model<Api>["compat"];
	}

	if (api === "anthropic-messages") {
		const compat: Record<string, unknown> = {};
		if (builtin?.api === "anthropic-messages" && builtin.compat) {
			const bc = builtin.compat as Record<string, unknown>;
			for (const key of [
				"forceAdaptiveThinking",
				"supportsTemperature",
				"supportsMidConvoEffort",
				"supportsMidConvoSystemMessages",
			]) {
				if (bc[key] !== undefined) compat[key] = bc[key];
			}
		}
		if (ADAPTIVE_THINKING.test(id)) {
			compat.forceAdaptiveThinking = true;
		}
		return Object.keys(compat).length > 0 ? (compat as Model<Api>["compat"]) : undefined;
	}

	return undefined;
}

function normalizeThinkingLevelMap(
	api: Api,
	map: Model<Api>["thinkingLevelMap"],
): Model<Api>["thinkingLevelMap"] {
	if (!map) return undefined;
	const normalized = { ...map };
	if (api === "openai-completions") {
		// Command Code's /chat/completions gateway validates reasoning_effort against:
		// "off" | "low" | "medium" | "high" | "xhigh" | "max" (rejects "none" and "minimal").
		if (normalized.off === "none") normalized.off = "off";
		if (normalized.minimal === "minimal") normalized.minimal = null;
	}
	return normalized;
}

export function toModel(item: CommandCodeModelListItem): Model<Api> | undefined {
	const api = pickApi(item);
	if (!api) return undefined;

	const builtin = resolveBuiltinModel(item.id);
	const family = FAMILIES.find((entry) => entry.match.test(item.id));

	const input: ("text" | "image")[] = item.modalities?.input
		? item.modalities.input.includes("image")
			? ["text", "image"]
			: ["text"]
		: builtin?.input
			? [...builtin.input]
			: family?.vision
				? ["text", "image"]
				: ["text"];

	// Numeric limits come from the first-party entry only (see
	// resolveFirstPartyBuiltinModel); other metadata may come from any match.
	const numericBuiltin = resolveFirstPartyBuiltinModel(item.id);
	const contextWindow =
		item.context_length || numericBuiltin?.contextWindow || builtin?.contextWindow || FALLBACK_CONTEXT_WINDOW;
	const maxTokens = Math.min(
		item.max_output_tokens || numericBuiltin?.maxTokens || FALLBACK_MAX_TOKENS,
		contextWindow,
	);

	const model: Model<Api> = {
		id: item.id,
		name: item.name || item.id,
		api,
		provider: PROVIDER_ID,
		baseUrl: api === "anthropic-messages" ? BASE_URL : OPENAI_BASE_URL,
		reasoning: item.reasoning ?? builtin?.reasoning ?? family?.reasoning ?? true,
		input,
		cost: item.pricing
			? {
					input: item.pricing.input ?? 0,
					output: item.pricing.output ?? 0,
					cacheRead: item.pricing.cache_read ?? 0,
					cacheWrite: item.pricing.cache_write ?? 0,
				}
			: NO_COST,
		contextWindow,
		maxTokens,
		...(builtin?.thinkingLevelMap
			? { thinkingLevelMap: normalizeThinkingLevelMap(api, builtin.thinkingLevelMap) }
			: {}),
		...(builtin?.promptCache ? { promptCache: { ...builtin.promptCache } } : {}),
		// CMD_ZDR=1 enforces zero-data-retention routing.
		...(envValue(ZDR_ENV) === "1" ? { headers: { [ZDR_HEADER]: "1" } } : {}),
	};

	const compat = buildCompat(api, item.id, builtin);
	if (compat) {
		model.compat = compat;
	}
	return model;
}

export async function loadModels(url = MODELS_URL, signal?: AbortSignal): Promise<Model<Api>[]> {
	const response = await fetch(url, { signal: signal ?? AbortSignal.timeout(MODELS_TIMEOUT_MS) });
	if (!response.ok) throw new Error(`Command Code /models returned ${response.status}`);
	const body = (await response.json()) as { data?: CommandCodeModelListItem[] };
	const items = Array.isArray(body.data) ? body.data : [];
	return items.map(toModel).filter((model): model is Model<Api> => model !== undefined);
}

function getTypesafeClassifier(): ProviderClassifier | undefined {
	const ts = builtinProviders().find((provider) => provider.id === "typesafe");
	if (!ts?.classify) return undefined;
	return {
		classify: (model, context, options) => ts.classify!(model, context, options),
	};
}

export interface CommandCodeProviderOptions {
	/** Static chat models (primarily for tests). When omitted, models are loaded dynamically via refreshModels. */
	models?: readonly Model<Api>[];
	/** Initial chat models for cold-start before models-store.json has a persisted entry. */
	initialModels?: readonly Model<Api>[];
	/** Override the /models endpoint URL. */
	modelsUrl?: string;
	/** Called when a network refresh fails so the extension can surface a lightweight TUI notice. */
	onRefreshError?: (reason: string, cachedChatCount: number) => void;
}

function hasPersistedCatalog(): boolean {
	try {
		const agentDir = process.env.PI_CODING_AGENT_DIR || join(homedir(), ".pi", "agent");
		const raw = readFileSync(join(agentDir, "models-store.json"), "utf8");
		const parsed = JSON.parse(raw) as Record<string, { models?: unknown[] } | undefined>;
		const entry = parsed?.[PROVIDER_ID];
		return Array.isArray(entry?.models) && entry.models.length > 0;
	} catch {
		return false;
	}
}

export function commandCodeProvider(
	modelsOrOptions?: readonly Model<Api>[] | CommandCodeProviderOptions,
): Provider<Api> {
	const options: CommandCodeProviderOptions = Array.isArray(modelsOrOptions)
		? { models: modelsOrOptions }
		: ((modelsOrOptions as CommandCodeProviderOptions | undefined) ?? {});

	const staticChatModels = options.models ?? [];
	const classifier = getTypesafeClassifier();
	const modelsUrl = options.modelsUrl ?? envValue(MODELS_URL_ENV) ?? MODELS_URL;
	const useDynamicFetch = options.models === undefined;

	if (!useDynamicFetch) {
		return createProvider<Api>({
			id: PROVIDER_ID,
			name: PROVIDER_NAME,
			auth: { apiKey: envApiKeyAuth("Command Code API key", ["CMD_API_KEY", "COMMAND_CODE_API_KEY"]) },
			models: [...staticChatModels, ...JEV_CLASSIFIER_MODELS],
			api: {
				"anthropic-messages": anthropicMessagesApi(),
				"openai-completions": openAICompletionsApi(),
				"openai-responses": openAIResponsesApi(),
			},
			...(classifier ? { classifiers: { "typesafe-system-one": classifier } } : {}),
		});
	}

	let dynamicChatModels: readonly Model<Api>[] = options.initialModels ?? [];
	const baseProvider = createProvider<Api>({
		id: PROVIDER_ID,
		name: PROVIDER_NAME,
		auth: { apiKey: envApiKeyAuth("Command Code API key", ["CMD_API_KEY", "COMMAND_CODE_API_KEY"]) },
		models: [...JEV_CLASSIFIER_MODELS],
		api: {
			"anthropic-messages": anthropicMessagesApi(),
			"openai-completions": openAICompletionsApi(),
			"openai-responses": openAIResponsesApi(),
		},
		...(classifier ? { classifiers: { "typesafe-system-one": classifier } } : {}),
	});

	return {
		...baseProvider,
		refreshModelsAuth: "configured",
		getModels: () => dynamicChatModels,
		getAllModels: () => [...dynamicChatModels, ...JEV_CLASSIFIER_MODELS],
		refreshModels: async (context) => {
			let cachedChatCount = dynamicChatModels.length;
			if (context.stored) {
				const restored = context.stored.models.filter(
					(model): model is Model<Api> =>
						model.provider === PROVIDER_ID && (model.type === undefined || model.type === "chat"),
				);
				if (restored.length > 0) {
					cachedChatCount = restored.length;
					if (
						!(await context.publish({
							update: () => {
								dynamicChatModels = restored;
							},
						}))
					) {
						return;
					}
				}
			}
			if (!context.allowNetwork || context.signal.aborted) return;
			try {
				const refreshed = await loadModels(modelsUrl, context.signal);
				if (context.signal.aborted) return;
				await context.publish({
					persist: { models: refreshed, checkedAt: Date.now() },
					update: () => {
						dynamicChatModels = refreshed;
					},
				});
			} catch (error) {
				if (!context.signal.aborted) {
					const reason = error instanceof Error ? error.message : String(error);
					options.onRefreshError?.(reason, cachedChatCount);
				}
				throw error;
			}
		},
	};
}

export default async function activate(pi: ExtensionAPI): Promise<void> {
	let notifyFn: ((message: string, type: "info" | "warning" | "error") => void) | undefined;
	let pendingNotice: string | undefined;
	let noticedOnce = false;

	const emitOfflineNotice = (reason: string, cachedChatCount: number) => {
		if (noticedOnce) return;
		noticedOnce = true;
		const message =
			cachedChatCount > 0
				? `Command Code: refresh failed (${reason}); using ${cachedChatCount} cached models.`
				: `Command Code: could not load the model list (${reason}).`;
		if (notifyFn) {
			notifyFn(message, "warning");
		} else {
			pendingNotice = message;
		}
	};

	pi.on("session_start", async (_event, ctx) => {
		notifyFn = (message, type) => ctx.ui.notify(message, type);
		if (pendingNotice) {
			ctx.ui.notify(pendingNotice, "warning");
			pendingNotice = undefined;
		}
	});

	const modelsUrl = envValue(MODELS_URL_ENV) ?? MODELS_URL;
	let initialModels: Model<Api>[] | undefined;

	// Only fetch during activation on a true cold start (no persisted cache yet and not offline).
	// Subsequent startups restore immediately from models-store.json with zero network blocking.
	if (!hasPersistedCatalog() && process.env.PI_OFFLINE === undefined) {
		try {
			initialModels = await loadModels(modelsUrl, AbortSignal.timeout(COLD_START_TIMEOUT_MS));
		} catch (error) {
			const reason = error instanceof Error ? error.message : String(error);
			emitOfflineNotice(reason, 0);
		}
	}

	pi.registerProvider(
		commandCodeProvider({
			modelsUrl,
			initialModels,
			onRefreshError: emitOfflineNotice,
		}),
	);
}
