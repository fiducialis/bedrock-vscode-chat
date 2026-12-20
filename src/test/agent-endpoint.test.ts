import * as assert from "assert";
import * as http from "http";
import * as vscode from "vscode";
import type { LanguageModelChatInformation } from "vscode";
import {
	CompletionBuilder,
	EndpointError,
	finishReason,
	toDelta,
	translateRequest,
} from "../agent-endpoint/chat-completions";
import {
	AgentEndpointServer,
	credentialMatches,
	requestCredential,
	statusForError,
	type EndpointBackend,
} from "../agent-endpoint/server";
import { buildEndpointModels, chatCompletionsUrl } from "../agent-endpoint/setup";
import { ReasoningDeltaPart, createThinkingReporter } from "../thinking";
import { withEffortConfiguration } from "../copilot-harness";

const MODEL = "anthropic.claude-sonnet-4-6";

function modelInfo(overrides: Partial<LanguageModelChatInformation> = {}): LanguageModelChatInformation {
	return withEffortConfiguration(
		{
			id: MODEL,
			name: "Claude Sonnet 4.6",
			family: "bedrock",
			version: "1",
			maxInputTokens: 200000,
			maxOutputTokens: 64000,
			capabilities: { toolCalling: true, imageInput: true },
			...overrides,
		} as LanguageModelChatInformation,
		{ enabled: true, effort: "high" }
	);
}

suite("agent endpoint: request translation", () => {
	test("maps roles, images, tool rounds and options", () => {
		const png = Buffer.from([0x89, 0x50, 0x4e, 0x47, 0, 0, 0, 0, 0, 0, 0, 0]).toString("base64");
		const t = translateRequest({
			model: MODEL,
			stream: true,
			stream_options: { include_usage: true },
			temperature: 0.3,
			max_completion_tokens: 1000,
			reasoning_effort: "low",
			tools: [{ type: "function", function: { name: "read", parameters: { type: "object", properties: {} } } }],
			messages: [
				{ role: "developer", content: "rules" },
				{ role: "user", content: [{ type: "text", text: "look" }, { type: "image_url", image_url: { url: `data:image/png;base64,${png}` } }] },
				{ role: "assistant", content: null, tool_calls: [{ id: "a", type: "function", function: { name: "read", arguments: '{"p":1}' } }] },
				{ role: "tool", tool_call_id: "a", content: "result" },
			],
		});

		assert.strictEqual(t.stream, true);
		assert.strictEqual(t.includeUsage, true);
		assert.deepStrictEqual(t.options.modelOptions, { temperature: 0.3, max_tokens: 1000 });
		assert.deepStrictEqual(t.options.modelConfiguration, { reasoningEffort: "low" });
		assert.strictEqual(t.options.tools?.[0].name, "read");

		const [system, user, assistant, results] = t.messages;
		assert.ok(system.role !== vscode.LanguageModelChatMessageRole.User && system.role !== vscode.LanguageModelChatMessageRole.Assistant);
		assert.strictEqual((user.content[1] as unknown as { mimeType: string }).mimeType, "image/png");
		const call = assistant.content[0] as vscode.LanguageModelToolCallPart;
		assert.ok(call instanceof vscode.LanguageModelToolCallPart);
		assert.deepStrictEqual(call.input, { p: 1 });
		assert.ok(results.content[0] instanceof vscode.LanguageModelToolResultPart);
	});

	test("answers tool calls the client left unanswered", () => {
		const t = translateRequest({
			model: MODEL,
			messages: [
				{ role: "assistant", tool_calls: [{ id: "a", function: { name: "f", arguments: "{}" } }, { id: "b", function: { name: "f" } }] },
				{ role: "tool", tool_call_id: "a", content: "done" },
				{ role: "user", content: "next" },
			],
		});
		const ids = t.messages[1].content.map((p) => (p as vscode.LanguageModelToolResultPart).callId);
		assert.deepStrictEqual(ids, ["a", "b"]);
		assert.strictEqual(t.messages.length, 3);
	});

	test("rejects what it cannot serve", () => {
		assert.throws(() => translateRequest({}), EndpointError);
		assert.throws(() => translateRequest({ model: MODEL, messages: [] }), /non-empty/);
		assert.throws(
			() => translateRequest({ model: MODEL, messages: [{ role: "user", content: [{ type: "image_url", image_url: { url: "https://x/y.png" } }] }] }),
			/data URLs/
		);
		assert.throws(() => translateRequest({ model: MODEL, messages: [{ role: "function", content: "x" }] }), /not supported/);
	});

	test("honors a forced tool choice only for a single tool", () => {
		const one = [{ type: "function", function: { name: "f" } }];
		const two = [...one, { type: "function", function: { name: "g" } }];
		const messages = [{ role: "user", content: "x" }];
		assert.strictEqual(translateRequest({ model: MODEL, messages, tools: one, tool_choice: "required" }).options.toolMode, vscode.LanguageModelChatToolMode.Required);
		assert.strictEqual(translateRequest({ model: MODEL, messages, tools: two, tool_choice: "required" }).options.toolMode, vscode.LanguageModelChatToolMode.Auto);
	});
});

suite("agent endpoint: response building", () => {
	test("streams role first, then text, reasoning, tool calls and finish", () => {
		const b = new CompletionBuilder(MODEL);
		const first = b.add({ kind: "reasoning", text: "hmm" }) as { choices: Array<{ delta: Record<string, unknown> }> };
		assert.deepStrictEqual(first.choices[0].delta, { role: "assistant", reasoning_content: "hmm" });
		const call = b.add({ kind: "toolCall", id: "c", name: "f", arguments: "{}" }) as { choices: Array<{ delta: { tool_calls: unknown[] } }> };
		assert.deepStrictEqual(call.choices[0].delta.tool_calls, [{ index: 0, id: "c", type: "function", function: { name: "f", arguments: "{}" } }]);
		assert.strictEqual(b.add({ kind: "usage", usage: { prompt_tokens: 1 } }), undefined);
		assert.deepStrictEqual(b.usageChunk().usage, { prompt_tokens: 1 });
		const done = b.completion(finishReason("end_turn", b.sawToolCall)) as { choices: Array<{ message: { content: unknown }; finish_reason: string }> };
		assert.strictEqual(done.choices[0].finish_reason, "tool_calls");
		assert.strictEqual(done.choices[0].message.content, null);
	});

	test("maps stop reasons", () => {
		assert.strictEqual(finishReason("end_turn", false), "stop");
		assert.strictEqual(finishReason("max_tokens", false), "length");
		assert.strictEqual(finishReason("guardrail_intervened", false), "content_filter");
		assert.strictEqual(finishReason(undefined, true), "tool_calls");
	});

	test("classifies reported parts", () => {
		assert.deepStrictEqual(toDelta(new vscode.LanguageModelTextPart("a")), { kind: "text", text: "a" });
		assert.deepStrictEqual(toDelta(new ReasoningDeltaPart("r")), { kind: "reasoning", text: "r" });
		const usage = new vscode.LanguageModelDataPart(new TextEncoder().encode('{"prompt_tokens":2}'), "usage");
		assert.deepStrictEqual(toDelta(usage), { kind: "usage", usage: { prompt_tokens: 2 } });
		assert.strictEqual(toDelta(new vscode.LanguageModelTextPart("")), undefined);
	});

	test("raw thinking display reports reasoning parts, never text", () => {
		const parts: unknown[] = [];
		const reporter = createThinkingReporter({ report: (p) => parts.push(p) }, "raw");
		reporter.delta("x");
		reporter.end({ signature: "s" });
		assert.strictEqual(parts.length, 1);
		assert.ok(parts[0] instanceof ReasoningDeltaPart);
	});
});

suite("agent endpoint: auth and errors", () => {
	test("reads bearer and api-key credentials", () => {
		assert.strictEqual(requestCredential({ authorization: "Bearer abc " }), "abc");
		assert.strictEqual(requestCredential({ "x-api-key": "k" }), "k");
		assert.strictEqual(requestCredential({ authorization: "Basic abc" }), undefined);
	});

	test("compares keys exactly", () => {
		assert.ok(credentialMatches("k1", "k1"));
		assert.ok(!credentialMatches("k1", "k2"));
		assert.ok(!credentialMatches(undefined, "k"));
		assert.ok(!credentialMatches("k", undefined));
	});

	test("maps failures to HTTP statuses", () => {
		const throttled = new Error("Rate exceeded");
		throttled.name = "ThrottlingException";
		assert.strictEqual(statusForError(throttled), 429);
		assert.strictEqual(statusForError(new Error("Message exceeds token limit (5 > 1)")), 400);
		assert.strictEqual(statusForError(new EndpointError(404, "x")), 404);
		assert.strictEqual(statusForError(new Error("socket hang up")), 502);
	});
});

suite("agent endpoint: setup", () => {
	test("writes only keys remote agent hosts accept", () => {
		const entries = buildEndpointModels(
			[
				modelInfo(),
				modelInfo({ id: `${MODEL}#think=low` }),
				modelInfo({ id: "amazon.nova-pro-v1:0", name: "Nova Pro", capabilities: { toolCalling: true } }),
			],
			chatCompletionsUrl("http://127.0.0.1:41870/")
		);
		assert.strictEqual(entries.length, 2, "effort variants are not separate models");
		assert.strictEqual(entries[0].url, "http://127.0.0.1:41870/v1/chat/completions");
		assert.strictEqual(entries[0].maxInputTokens + entries[0].maxOutputTokens, 200000);
		assert.strictEqual(entries[0].defaultReasoningEffort, "high");
		assert.strictEqual(entries[1].supportsReasoningEffort, undefined);
		// An output ceiling that is most of the window is capped, leaving room for input.
		const [lopsided] = buildEndpointModels(
			[modelInfo({ id: "qwen.x", maxInputTokens: 262144, maxOutputTokens: 235929 })],
			"u"
		);
		assert.deepStrictEqual([lopsided.maxInputTokens, lopsided.maxOutputTokens], [196608, 65536]);
		const allowed = new Set([
			"id",
			"name",
			"url",
			"toolCalling",
			"vision",
			"maxInputTokens",
			"maxOutputTokens",
			"supportsReasoningEffort",
			"defaultReasoningEffort",
		]);
		for (const entry of entries) {
			for (const key of Object.keys(entry)) {
				assert.ok(allowed.has(key), `unexpected key ${key}`);
			}
		}
	});
});

suite("agent endpoint: server", () => {
	const KEY = "test-key";
	let server: AgentEndpointServer;
	let lastOptions: vscode.LanguageModelChatRequestHandleOptions | undefined;

	const backend: EndpointBackend = {
		listModels: async () => [modelInfo()],
		run: async (_model, _messages, options, progress) => {
			lastOptions = options;
			progress.report(new ReasoningDeltaPart("think") as unknown as vscode.LanguageModelResponsePart);
			progress.report(new vscode.LanguageModelTextPart("hello"));
			return { stopReason: "end_turn" };
		},
	};

	function call(method: string, path: string, body?: unknown, headers: http.OutgoingHttpHeaders = {}): Promise<{ status: number; body: string }> {
		return new Promise((resolve, reject) => {
			const req = http.request(
				{ host: "127.0.0.1", port: server.port, method, path, headers: { "content-type": "application/json", ...headers } },
				(res) => {
					let data = "";
					res.on("data", (c: Buffer) => (data += c.toString()));
					res.on("end", () => resolve({ status: res.statusCode ?? 0, body: data }));
				}
			);
			req.on("error", reject);
			req.end(body === undefined ? undefined : JSON.stringify(body));
		});
	}

	suiteSetup(async () => {
		server = new AgentEndpointServer(backend, async () => KEY);
		await server.start(0);
	});

	suiteTeardown(async () => {
		await server.stop();
	});

	test("requires the key", async () => {
		assert.strictEqual((await call("GET", "/health")).status, 200);
		assert.strictEqual((await call("GET", "/v1/models")).status, 401);
		assert.strictEqual((await call("GET", "/v1/models", undefined, { authorization: `Bearer ${KEY}` })).status, 200);
	});

	test("streams a completion", async () => {
		const res = await call(
			"POST",
			"/v1/chat/completions",
			{ model: MODEL, stream: true, reasoning_effort: "medium", messages: [{ role: "user", content: "hi" }] },
			{ authorization: `Bearer ${KEY}` }
		);
		assert.strictEqual(res.status, 200);
		const events = res.body.split("\n\n").filter(Boolean).map((l) => l.replace(/^data: /, ""));
		assert.strictEqual(events[events.length - 1], "[DONE]");
		const deltas = events.slice(0, -1).map((e) => JSON.parse(e).choices[0]);
		assert.strictEqual(deltas[0].delta.reasoning_content, "think");
		assert.strictEqual(deltas[1].delta.content, "hello");
		assert.strictEqual(deltas[2].finish_reason, "stop");
		assert.deepStrictEqual((lastOptions as { modelConfiguration?: unknown }).modelConfiguration, { reasoningEffort: "medium" });
	});

	test("reports an unknown model", async () => {
		const res = await call("POST", "/chat/completions", { model: "nope", messages: [{ role: "user", content: "hi" }] }, { authorization: `Bearer ${KEY}` });
		assert.strictEqual(res.status, 404);
		assert.match(JSON.parse(res.body).error.message, /not available/);
	});
});
