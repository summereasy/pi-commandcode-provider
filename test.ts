/**
 * Deterministic model-mapping, offline-cache, and classifier tests + optional
 * live check against the Command Code API.
 *
 *   node test.ts                                      # unit tests
 *   node test.ts --live                               # list the live catalog
 *   CMD_API_KEY=... node test.ts --live               # one model per API + Jev
 *   CMD_API_KEY=... node test.ts --live claude-sonnet-5
 *   CMD_API_KEY=... node test.ts --live --all
 *   CMD_API_KEY=... node test.ts --live --reasoning high deepseek/deepseek-v4.1-flash
 */

import assert from "node:assert/strict";
import {
	createModels,
	InMemoryCredentialStore,
	InMemoryModelsStore,
	type Api,
	type ClassifierModel,
	type Model,
	type ThinkingLevel,
} from "@earendil-works/pi-ai";
import {
	commandCodeProvider,
	JEV_CLASSIFIER_MODELS,
	loadModels,
	resolveBuiltinModel,
	resolveFirstPartyBuiltinModel,
} from "./index.ts";

const DEFAULT_IDS = ["claude-sonnet-5", "gpt-5.6-luna", "deepseek/deepseek-v4.1-flash"];

const WEATHER_TOOL = {
	name: "get_weather",
	description: "Get the current weather for a city.",
	parameters: {
		type: "object" as const,
		properties: { city: { type: "string" as const, description: "City name" } },
		required: ["city"],
		additionalProperties: false,
	},
};

async function testModelMappingAndBuiltinEnrichment(): Promise<void> {
	const fixture = {
		data: [
			{ id: "claude-opus-5-5", supported_endpoints: ["/messages"], context_length: 1_000_000 },
			{ id: "gpt-6.2-sol", supported_endpoints: ["/chat/completions", "/responses"] },
			{
				id: "deepseek/deepseek-v4.1-flash",
				supported_endpoints: ["/chat/completions", "/responses", "/messages"],
				context_length: 1_000_000,
			},
			{
				id: "deepseek/deepseek-v4.1-flash-fast",
				supported_endpoints: ["/chat/completions", "/responses"],
			},
			{
				id: "meta/muse-ember-1.1",
				supported_endpoints: ["/chat/completions", "/responses"],
			},
			{
				id: "google/gemini-4-carbon",
				supported_endpoints: ["/chat/completions", "/responses"],
				context_length: 1_000_000,
			},
			{ id: "vendor/new-model", supported_endpoints: ["/chat/completions", "/responses"] },
			{
				id: "vendor/capable-model",
				supported_endpoints: ["/chat/completions"],
				reasoning: true,
				modalities: { input: ["text", "image"] },
				max_output_tokens: 8_192,
			},
			{ id: "vendor/unsupported", supported_endpoints: ["/unknown"] },
		],
	};
	const url = `data:application/json,${encodeURIComponent(JSON.stringify(fixture))}`;
	const models = await loadModels(url);

	assert.equal(models.length, 8);

	const byId = new Map(models.map((m) => [m.id, m]));

	// Protocol selection: Claude -> /messages, GPT -> /responses, others -> /chat/completions
	assert.equal(byId.get("claude-opus-5-5")?.api, "anthropic-messages");
	assert.equal(byId.get("gpt-6.2-sol")?.api, "openai-responses");
	assert.equal(byId.get("deepseek/deepseek-v4.1-flash")?.api, "openai-completions");
	assert.equal(byId.get("meta/muse-ember-1.1")?.api, "openai-completions");
	assert.equal(byId.get("google/gemini-4-carbon")?.api, "openai-completions");
	assert.equal(byId.get("vendor/new-model")?.api, "openai-completions");

	// Built-in catalog enrichment (thinkingLevelMap, maxTokens, vision)
	const deepseek = byId.get("deepseek/deepseek-v4.1-flash")!;
	assert.equal(deepseek.thinkingLevelMap?.off, "off", "openai-completions should map 'none' to 'off' for Command Code");
	assert.ok(deepseek.thinkingLevelMap?.max, "deepseek-v4.1-flash should inherit max thinking level");
	// Regression: maxTokens must come from DeepSeek's first-party entry (384000, via the
	// deepseek-v4.1-flash -> deepseek-flash alias), NOT OpenRouter's aggregator cap (943718),
	// which Command Code rejects with HTTP 400 when pi sends it as max_tokens.
	assert.equal(deepseek.maxTokens, 384_000, "deepseek-v4.1-flash maxTokens should be the first-party limit");
	assert.equal(resolveFirstPartyBuiltinModel("deepseek/deepseek-v4.1-flash")?.provider, "deepseek");
	assert.equal(resolveFirstPartyBuiltinModel("deepseek/deepseek-v4.1-flash")?.maxTokens, 384_000);

	const deepseekFast = byId.get("deepseek/deepseek-v4.1-flash-fast")!;
	assert.ok(deepseekFast.thinkingLevelMap?.max, "deepseek-v4.1-flash-fast should inherit base model thinkingLevelMap");
	assert.equal(deepseekFast.maxTokens, 384_000, "deepseek-v4.1-flash-fast should inherit first-party maxTokens via alias");

	const muse = byId.get("meta/muse-ember-1.1")!;
	assert.equal(muse.thinkingLevelMap?.minimal, null, "openai-completions should drop unsupported 'minimal' level");
	assert.equal(muse.thinkingLevelMap?.xhigh, "xhigh");
	assert.equal(muse.thinkingLevelMap?.max, "max");
	assert.equal(muse.thinkingLevelMap?.off, null);
	assert.equal(muse.maxTokens, 524_288, "muse-ember-1.1 maxTokens should come from Meta's first-party entry");

	const gemini = byId.get("google/gemini-4-carbon")!;
	assert.equal(gemini.maxTokens, 32_768, "gemini-4-carbon maxTokens should be Google's first-party limit, not OpenRouter's 943718");

	const claude = byId.get("claude-opus-5-5")!;
	assert.equal(claude.thinkingLevelMap?.xhigh, "xhigh");
	assert.equal(claude.thinkingLevelMap?.max, "max");
	assert.equal((claude.compat as Record<string, unknown> | undefined)?.forceAdaptiveThinking, true);

	// Fallback behavior for unknown models
	const unknown = byId.get("vendor/new-model")!;
	assert.deepEqual(unknown.input, ["text"]);
	assert.equal(unknown.maxTokens, 32_768, "unknown model should fall back to 32768 maxTokens");

	// No model may advertise an output cap larger than its context window
	for (const model of models) {
		assert.ok(model.maxTokens <= model.contextWindow, `${model.id}: maxTokens ${model.maxTokens} > contextWindow ${model.contextWindow}`);
	}
	assert.deepEqual(unknown.compat, { supportsDeveloperRole: false, maxTokensField: "max_tokens" });

	const capable = byId.get("vendor/capable-model")!;
	assert.equal(capable.maxTokens, 8_192);
	assert.deepEqual(capable.input, ["text", "image"]);

	// Sanity check resolveBuiltinModel helper directly
	assert.ok(resolveBuiltinModel("xai/grok-4.7")?.thinkingLevelMap?.xhigh);
}

async function testOfflineCacheAndJevRegistration(): Promise<void> {
	const fixture = {
		data: [
			{
				id: "deepseek/deepseek-v4.1-flash",
				supported_endpoints: ["/chat/completions", "/responses", "/messages"],
				context_length: 1_000_000,
			},
		],
	};
	const goodUrl = `data:application/json,${encodeURIComponent(JSON.stringify(fixture))}`;
	const badUrl = "http://127.0.0.1:1/unreachable-commandcode-models";

	const store = new InMemoryModelsStore();
	const credentials = new InMemoryCredentialStore();
	await credentials.modify("command-code", async () => ({ type: "api_key", key: "test-key" }));

	// 1. Online startup populates store
	const onlineModels = createModels({ credentials, modelsStore: store });
	onlineModels.setProvider(commandCodeProvider({ modelsUrl: goodUrl }));
	await onlineModels.refresh({ allowNetwork: true });
	assert.equal(onlineModels.getModels("command-code").length, 1);
	assert.equal(onlineModels.getAllModels("command-code").filter((m) => m.type === "classifier").length, JEV_CLASSIFIER_MODELS.length);

	// 2. Offline startup (allowNetwork: false) restores persisted catalog without network
	const offlineModels = createModels({ credentials, modelsStore: store });
	offlineModels.setProvider(commandCodeProvider({ modelsUrl: badUrl }));
	await offlineModels.refresh({ allowNetwork: false });
	assert.equal(offlineModels.getModels("command-code").length, 1);
	assert.equal(offlineModels.getModels("command-code")[0]?.id, "deepseek/deepseek-v4.1-flash");

	// 3. Failed network refresh keeps cached models and invokes onRefreshError
	const errors: { reason: string; cached: number }[] = [];
	const failingModels = createModels({ credentials, modelsStore: store });
	failingModels.setProvider(
		commandCodeProvider({
			modelsUrl: badUrl,
			onRefreshError: (reason, cached) => errors.push({ reason, cached }),
		}),
	);
	await failingModels.refresh({ allowNetwork: true });
	assert.equal(errors.length, 1);
	assert.equal(errors[0]?.cached, 1);
	assert.equal(failingModels.getModels("command-code").length, 1);
	assert.equal(
		failingModels.getModelOfType("classifier", "command-code", "typesafe/jev")?.api,
		"typesafe-system-one",
	);
}

async function main(): Promise<void> {
	if (!process.argv.includes("--live")) {
		await testModelMappingAndBuiltinEnrichment();
		await testOfflineCacheAndJevRegistration();
		console.log("all unit tests: ok");
		return;
	}

	const apiKey = process.env.CMD_API_KEY;
	const args = process.argv.slice(2).filter((arg) => arg !== "--live");
	const all = args.includes("--all");
	const reasoningIndex = args.indexOf("--reasoning");
	const reasoning = reasoningIndex >= 0 ? (args[reasoningIndex + 1] as ThinkingLevel) : undefined;
	const requested = args.filter(
		(arg, index) => !arg.startsWith("--") && (reasoningIndex < 0 || index !== reasoningIndex + 1),
	);

	const catalog = await loadModels();
	console.log(`catalog: ${catalog.length} chat models + ${JEV_CLASSIFIER_MODELS.length} classifier models (live)`);
	const byApi = new Map<Api, number>();
	for (const model of catalog) byApi.set(model.api, (byApi.get(model.api) ?? 0) + 1);
	for (const [api, count] of [...byApi].sort()) console.log(`  ${api}: ${count}`);
	const withTlm = catalog.filter((model) => model.thinkingLevelMap !== undefined).length;
	console.log(`  with thinkingLevelMap: ${withTlm}/${catalog.length}`);

	if (!apiKey) {
		console.log("\nCMD_API_KEY is unset, skipping live completions.");
		return;
	}

	const models = createModels();
	models.setProvider(commandCodeProvider(catalog));
	const targets: Model<Api>[] = all
		? catalog
		: (requested.length > 0 ? requested : DEFAULT_IDS).map((id) => {
				const model = catalog.find((entry) => entry.id === id);
				if (!model) throw new Error(`unknown model: ${id}`);
				return model;
			});

	let failed = 0;
	for (const model of targets) {
		const result = await models.completeSimple(
			model,
			{
				systemPrompt: "Call the tool. Do not answer from memory.",
				messages: [{ role: "user", content: "Weather in Lisbon?", timestamp: Date.now() }],
				tools: [WEATHER_TOOL],
			},
			{ apiKey, maxTokens: reasoning ? 4096 : 512, ...(reasoning ? { reasoning } : {}) },
		);
		const calls = result.content.filter((block) => block.type === "toolCall").length;
		const thinking = result.content.filter((block) => block.type === "thinking").length;
		const status = result.stopReason === "error" ? "ERROR" : calls > 0 ? "tool" : result.stopReason;
		if (result.stopReason === "error") failed++;
		console.log(
			`${String(status).padEnd(6)} ${model.api.padEnd(19)} ${model.id.padEnd(38)}` +
				`${reasoning ? ` think=${thinking}/${result.usage.reasoning ?? 0}` : ""}` +
				`${result.errorMessage ? ` ${result.errorMessage.slice(0, 100)}` : ""}`,
		);
	}

	// Also verify Jev classifier live when no specific chat-only model list was requested
	if (requested.length === 0) {
		const jev = models.getModelOfType("classifier", "command-code", "typesafe/jev") as
			| ClassifierModel<"typesafe-system-one">
			| undefined;
		if (!jev) throw new Error("typesafe/jev classifier not registered");
		const jevResult = await models.classify(
			jev,
			{
				state: { prompt: "Fix a typo in README.md" },
				questions: {
					complexity: {
						type: "choice",
						instructions: "Classify task complexity",
						criteria: {
							simple: "Trivial edit or typo fix",
							complex: "Architectural refactor or deep debugging",
						},
					},
				},
			},
			{ apiKey },
		);
		const ok = jevResult.stopReason === "stop";
		if (!ok) failed++;
		console.log(
			`${(ok ? "ok" : "ERROR").padEnd(6)} ${jev.api.padEnd(19)} ${jev.id.padEnd(38)} ` +
				`${ok ? JSON.stringify(jevResult.answers.complexity) : (jevResult.errorMessage ?? "")}`,
		);
	}

	console.log(`\n${targets.length} chat models | failed=${failed}`);
	if (failed > 0) process.exitCode = 1;
}

await main();
