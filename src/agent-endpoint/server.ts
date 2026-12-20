import * as http from "http";
import { createHash, timingSafeEqual } from "crypto";
import * as vscode from "vscode";
import type { LanguageModelChatInformation } from "vscode";
import type { ChatRequestOutcome, ChatRequestOverrides } from "../providers/chat-request.handler";
import { logger } from "../logger";
import {
	CompletionBuilder,
	EndpointError,
	errorBody,
	finishReason,
	toDelta,
	translateRequest,
	type TranslatedRequest,
} from "./chat-completions";

/** What the server needs from the extension. A seam so the server is testable without Bedrock. */
export interface EndpointBackend {
	listModels(): Promise<readonly LanguageModelChatInformation[]>;
	run(
		model: LanguageModelChatInformation,
		messages: readonly vscode.LanguageModelChatMessage[],
		options: vscode.LanguageModelChatRequestHandleOptions,
		progress: vscode.Progress<vscode.LanguageModelResponsePart>,
		token: vscode.CancellationToken,
		overrides: ChatRequestOverrides
	): Promise<ChatRequestOutcome | undefined>;
}

/** Largest request body accepted. Image-heavy agent turns run to several MB. */
export const MAX_BODY_BYTES = 64 * 1024 * 1024;

/** The paths the endpoint serves, with and without the `/v1` prefix clients add. */
const CHAT_PATHS = new Set(["/v1/chat/completions", "/chat/completions"]);
const MODEL_PATHS = new Set(["/v1/models", "/models"]);

function digest(value: string): Buffer {
	return createHash("sha256").update(value, "utf8").digest();
}

/**
 * The credential a request carries: a bearer token, or the `api-key` /
 * `x-api-key` headers some clients send instead.
 */
export function requestCredential(headers: http.IncomingHttpHeaders): string | undefined {
	const auth = headers.authorization;
	if (typeof auth === "string") {
		const match = /^Bearer\s+(.+)$/i.exec(auth.trim());
		if (match) {
			return match[1].trim();
		}
	}
	for (const name of ["api-key", "x-api-key"]) {
		const value = headers[name];
		if (typeof value === "string" && value.trim()) {
			return value.trim();
		}
	}
	return undefined;
}

/** Constant-time comparison, so the key cannot be recovered by timing. */
export function credentialMatches(presented: string | undefined, expected: string | undefined): boolean {
	if (!presented || !expected) {
		return false;
	}
	return timingSafeEqual(digest(presented), digest(expected));
}

/**
 * HTTP status for a failure the handler threw. A throttled Bedrock call is a
 * 429 so the client backs off and retries; a request that cannot fit the
 * context window is the client's to fix.
 */
export function statusForError(err: unknown): number {
	if (err instanceof EndpointError) {
		return err.status;
	}
	const text = err instanceof Error ? `${err.name} ${err.message}` : String(err);
	if (/Throttling|Too many requests|rate exceeded|ServiceQuotaExceeded/i.test(text)) {
		return 429;
	}
	if (/exceeds token limit|too long|context window|ValidationException|Invalid request/i.test(text)) {
		return 400;
	}
	if (/ServiceUnavailable|ModelNotReady/i.test(text)) {
		return 503;
	}
	return 502;
}

/**
 * An OpenAI Chat Completions endpoint backed by this extension's Bedrock
 * provider, for agent hosts that call model endpoints directly.
 *
 * Binds to loopback only. In a Codespace or other remote, the remote agent host
 * runs on the same machine as this extension host, so it reaches the endpoint
 * at `127.0.0.1` without the port ever being exposed. Every request except
 * `/health` must carry the endpoint's API key.
 */
export class AgentEndpointServer {
	private server: http.Server | undefined;
	private readonly active = new Set<vscode.CancellationTokenSource>();

	constructor(
		private readonly backend: EndpointBackend,
		private readonly getApiKey: () => Promise<string | undefined>
	) {}

	/** The bound port, once listening. */
	get port(): number | undefined {
		const address = this.server?.address();
		return address && typeof address === "object" ? address.port : undefined;
	}

	get listening(): boolean {
		return this.server?.listening === true;
	}

	async start(port: number, host = "127.0.0.1"): Promise<void> {
		await this.stop();
		const server = http.createServer((req, res) => {
			void this.route(req, res).catch((err) => {
				logger.error("[Agent Endpoint] Unhandled request failure", err);
				if (!res.headersSent) {
					this.sendJson(res, 500, errorBody(err instanceof Error ? err : new Error(String(err))));
				} else {
					res.end();
				}
			});
		});
		// Agent turns can think for minutes before the first token.
		server.requestTimeout = 0;
		server.headersTimeout = 60_000;
		server.keepAliveTimeout = 65_000;
		await new Promise<void>((resolve, reject) => {
			const onError = (err: Error) => {
				server.removeListener("listening", onListening);
				reject(err);
			};
			const onListening = () => {
				server.removeListener("error", onError);
				resolve();
			};
			server.once("error", onError);
			server.once("listening", onListening);
			server.listen(port, host);
		});
		server.on("error", (err) => logger.error("[Agent Endpoint] Server error", err));
		this.server = server;
		logger.log(`[Agent Endpoint] Listening on http://${host}:${this.port}/v1`);
	}

	async stop(): Promise<void> {
		for (const source of this.active) {
			source.cancel();
		}
		const server = this.server;
		this.server = undefined;
		if (!server) {
			return;
		}
		await new Promise<void>((resolve) => {
			server.close(() => resolve());
			server.closeAllConnections?.();
		});
		logger.log("[Agent Endpoint] Stopped");
	}

	private async route(req: http.IncomingMessage, res: http.ServerResponse): Promise<void> {
		const path = (req.url ?? "/").split("?")[0].replace(/\/+$/, "") || "/";

		if (path === "/health" && req.method === "GET") {
			this.sendJson(res, 200, { status: "ok" });
			return;
		}

		const known = CHAT_PATHS.has(path) || MODEL_PATHS.has(path);
		if (!known) {
			this.sendJson(res, 404, errorBody(new EndpointError(404, `No route for ${req.method} ${path}.`)));
			return;
		}

		const presented = requestCredential(req.headers);
		if (!credentialMatches(presented, await this.getApiKey())) {
			// Never log the key itself, only enough to tell the two failure modes apart.
			logger.warn(
				`[Agent Endpoint] Rejected ${req.method} ${path}: ` +
					(presented
						? `wrong API key (${presented.length} chars, starts "${presented.slice(0, 4)}"; ` +
							`the endpoint's key starts "bedrock-endpoint-"). Re-enter the key in Chat: Manage Language Models.`
						: "no API key sent. The Custom Endpoint group's apiKey is missing or empty.")
			);
			this.sendJson(res, 401, errorBody(new EndpointError(401, "Invalid API key.", "authentication_error")));
			return;
		}

		if (MODEL_PATHS.has(path)) {
			if (req.method !== "GET") {
				this.sendJson(res, 405, errorBody(new EndpointError(405, "Use GET.")));
				return;
			}
			const models = await this.backend.listModels();
			this.sendJson(res, 200, {
				object: "list",
				data: models.map((m) => ({ id: m.id, object: "model", created: 0, owned_by: "aws-bedrock" })),
			});
			return;
		}

		if (req.method !== "POST") {
			this.sendJson(res, 405, errorBody(new EndpointError(405, "Use POST.")));
			return;
		}

		let request: TranslatedRequest;
		try {
			request = translateRequest(await readJson(req));
		} catch (err) {
			const error = err instanceof Error ? err : new Error(String(err));
			this.sendJson(res, statusForError(err), errorBody(error));
			return;
		}
		await this.complete(request, res);
	}

	private async findModel(id: string): Promise<LanguageModelChatInformation> {
		const models = await this.backend.listModels();
		const model = models.find((m) => m.id === id);
		if (!model) {
			const known = models.slice(0, 5).map((m) => m.id).join(", ");
			throw new EndpointError(
				404,
				models.length === 0
					? `Model "${id}" is not available: no Bedrock models were discovered. Check the Bedrock Chat output channel.`
					: `Model "${id}" is not available in this region or account. Available models include: ${known}.`,
				"invalid_request_error",
				"model"
			);
		}
		return model;
	}

	private async complete(request: TranslatedRequest, res: http.ServerResponse): Promise<void> {
		const started = Date.now();
		const source = new vscode.CancellationTokenSource();
		this.active.add(source);
		res.on("close", () => {
			if (!res.writableEnded) {
				source.cancel();
			}
		});

		const builder = new CompletionBuilder(request.model);
		const writeChunk = (chunk: Record<string, unknown>) => {
			if (!res.headersSent) {
				res.writeHead(200, {
					"Content-Type": "text/event-stream; charset=utf-8",
					"Cache-Control": "no-cache",
					Connection: "keep-alive",
					"X-Accel-Buffering": "no",
				});
			}
			res.write(`data: ${JSON.stringify(chunk)}\n\n`);
		};

		try {
			const model = await this.findModel(request.model);
			logger.log("[Agent Endpoint] Chat completion", {
				model: model.id,
				messages: request.messages.length,
				tools: request.options.tools?.length ?? 0,
				stream: request.stream,
				...(request.options.modelConfiguration ? { effort: request.options.modelConfiguration.reasoningEffort } : {}),
			});

			const progress: vscode.Progress<vscode.LanguageModelResponsePart> = {
				report: (part) => {
					if (source.token.isCancellationRequested) {
						return;
					}
					const delta = toDelta(part);
					const chunk = delta && builder.add(delta);
					if (chunk && request.stream) {
						writeChunk(chunk);
					}
				},
			};

			const outcome = await this.backend.run(model, request.messages, request.options, progress, source.token, {
				// Reasoning goes out as `reasoning_content`, never mixed into the answer.
				thinkingDisplay: "raw",
			});
			if (source.token.isCancellationRequested) {
				return;
			}

			const reason = finishReason(outcome?.stopReason, builder.sawToolCall);
			if (request.stream) {
				writeChunk(builder.finish(reason));
				if (request.includeUsage) {
					writeChunk(builder.usageChunk());
				}
				res.end("data: [DONE]\n\n");
			} else {
				this.sendJson(res, 200, builder.completion(reason));
			}
			logger.log("[Agent Endpoint] Completed", {
				model: model.id,
				finishReason: reason,
				ms: Date.now() - started,
			});
		} catch (err) {
			if (source.token.isCancellationRequested) {
				logger.log("[Agent Endpoint] Request cancelled by client");
				return;
			}
			const error = err instanceof Error ? err : new Error(String(err));
			logger.error("[Agent Endpoint] Request failed", { model: request.model, error: error.message });
			if (!res.headersSent) {
				this.sendJson(res, statusForError(err), errorBody(error));
			} else {
				// Mid-stream: the status is already sent, so report the error in-band.
				res.end(`data: ${JSON.stringify(errorBody(error))}\n\n`);
			}
		} finally {
			this.active.delete(source);
			source.dispose();
		}
	}

	private sendJson(res: http.ServerResponse, status: number, body: unknown): void {
		const payload = JSON.stringify(body);
		res.writeHead(status, {
			"Content-Type": "application/json; charset=utf-8",
			"Content-Length": Buffer.byteLength(payload),
		});
		res.end(payload);
	}
}

/** Read and parse a JSON body, enforcing {@link MAX_BODY_BYTES}. */
async function readJson(req: http.IncomingMessage): Promise<unknown> {
	const type = req.headers["content-type"];
	if (type && !/^application\/json\b/i.test(type)) {
		throw new EndpointError(415, "The request body must be application/json.");
	}
	const chunks: Buffer[] = [];
	let size = 0;
	for await (const chunk of req) {
		const buffer = chunk as Buffer;
		size += buffer.length;
		if (size > MAX_BODY_BYTES) {
			req.destroy();
			throw new EndpointError(413, `The request body exceeds ${MAX_BODY_BYTES / (1024 * 1024)} MB.`);
		}
		chunks.push(buffer);
	}
	try {
		return JSON.parse(Buffer.concat(chunks).toString("utf8"));
	} catch {
		throw new EndpointError(400, "The request body is not valid JSON.");
	}
}
