import * as vscode from "vscode";
import { randomBytes } from "crypto";
import type { LanguageModelChatInformation } from "vscode";
import { VARIANT_SEPARATOR } from "../thinking-variants";
import { REASONING_EFFORT_CONFIG_KEY } from "../copilot-harness";
import { logger } from "../logger";

/** Secret-storage key holding the endpoint's API key. */
export const ENDPOINT_KEY_SECRET = "bedrock.agentEndpoint.apiKey";

export const SETUP_ENDPOINT_COMMAND = "bedrock.agentEndpoint.setup";
export const COPY_ENDPOINT_KEY_COMMAND = "bedrock.agentEndpoint.copyApiKey";
export const ROTATE_ENDPOINT_KEY_COMMAND = "bedrock.agentEndpoint.rotateApiKey";

export const ENDPOINT_ENABLED_SETTING = "agentEndpoint.enabled";
export const ENDPOINT_PORT_SETTING = "agentEndpoint.port";
export const DEFAULT_ENDPOINT_PORT = 41870;

/** Display name of the Custom Endpoint provider group the setup suggests. */
export const ENDPOINT_GROUP_NAME = "AWS Bedrock";

/** Read the endpoint's API key, creating one on first use. */
export async function ensureEndpointKey(secrets: vscode.SecretStorage): Promise<string> {
	const existing = await secrets.get(ENDPOINT_KEY_SECRET);
	if (existing) {
		return existing;
	}
	return rotateEndpointKey(secrets);
}

/** Replace the endpoint's API key. Clients holding the old key are rejected from now on. */
export async function rotateEndpointKey(secrets: vscode.SecretStorage): Promise<string> {
	const key = `bedrock-endpoint-${randomBytes(24).toString("base64url")}`;
	await secrets.store(ENDPOINT_KEY_SECRET, key);
	return key;
}

/** One model entry of a Custom Endpoint provider group in `chatLanguageModels.json`. */
export interface CustomEndpointModel {
	id: string;
	name: string;
	url: string;
	toolCalling: boolean;
	vision: boolean;
	maxInputTokens: number;
	maxOutputTokens: number;
	supportsReasoningEffort?: string[];
	defaultReasoningEffort?: string;
}

/**
 * The Custom Endpoint model entries for the given models.
 *
 * Only keys that the remote agent host forwards as-is are written. In
 * particular no `modelOptions`, `requestHeaders` or `streaming`: any of those
 * keeps a model on the window's bridge, which a remote host does not have, so
 * the model would silently not appear there.
 *
 * `maxInputTokens` is the context window minus the output limit, because VS
 * Code takes the sum of the two as the model's window.
 *
 * Pure (no I/O) so it is unit-testable.
 */
export function buildEndpointModels(
	models: readonly LanguageModelChatInformation[],
	chatCompletionsUrl: string
): CustomEndpointModel[] {
	const entries: CustomEndpointModel[] = [];
	const seen = new Set<string>();
	for (const model of models) {
		// Effort variants are picker rows over one model; the effort control below
		// covers them.
		if (model.id.includes(VARIANT_SEPARATOR) || seen.has(model.id)) {
			continue;
		}
		seen.add(model.id);
		// The window is input + output. Some discovered output ceilings are most
		// of the window, which would leave the harness a tiny input budget and
		// make it compact constantly, so output is capped at a quarter of the
		// window when it would otherwise take more than half.
		const window = Math.max(2, Math.floor(model.maxInputTokens));
		let maxOutputTokens = Math.max(1, Math.floor(model.maxOutputTokens));
		if (maxOutputTokens > window / 2) {
			maxOutputTokens = Math.max(1, Math.floor(window / 4));
		}
		const maxInputTokens = Math.max(1, window - maxOutputTokens);
		const effort = (
			model as { configurationSchema?: { properties?: Record<string, { enum?: unknown[]; default?: unknown }> } }
		).configurationSchema?.properties?.[REASONING_EFFORT_CONFIG_KEY];
		const efforts = effort?.enum?.filter((value): value is string => typeof value === "string");
		entries.push({
			id: model.id,
			name: model.name,
			url: chatCompletionsUrl,
			toolCalling: model.capabilities?.toolCalling !== false,
			vision: model.capabilities?.imageInput === true,
			maxInputTokens,
			maxOutputTokens,
			...(efforts && efforts.length > 0
				? {
						supportsReasoningEffort: efforts,
						...(typeof effort?.default === "string" ? { defaultReasoningEffort: effort.default } : {}),
					}
				: {}),
		});
	}
	return entries;
}

/** The Chat Completions URL a client calls for a given endpoint base (scheme, host and port). */
export function chatCompletionsUrl(base: string): string {
	return `${base.replace(/\/+$/, "")}/v1/chat/completions`;
}

/** A commented snippet of the `models` array only, for the setup document. */
export function setupDocument(models: readonly CustomEndpointModel[], url: string): string {
	return [
		"// AWS Bedrock agent endpoint for the Copilot harness on a remote agent host",
		"// (Codespaces, SSH, WSL, dev containers).",
		"//",
		`// Endpoint: ${url}`,
		"//",
		'// 1. Run "Chat: Manage Language Models", select Add Models > Custom Endpoint.',
		`//    Name the group "${ENDPOINT_GROUP_NAME}", paste the API key (already on your`,
		'//    clipboard, or run "AWS Bedrock: Copy Agent Endpoint API Key") and choose',
		"//    Chat Completions.",
		"// 2. VS Code opens chatLanguageModels.json. In the group it just wrote, replace",
		'//    ONLY the value of "models" with the array below. Leave the group\'s',
		'//    "name", "vendor" and "apiKey" exactly as VS Code wrote them. The group',
		"//    should end up looking like this:",
		"//",
		"//      {",
		`//        "name": "${ENDPOINT_GROUP_NAME}",`,
		'//        "vendor": "customendpoint",',
		'//        "apiKey": "${input:chat.lm.secret.<id VS Code generated>}",',
		'//        "apiType": "chat-completions",',
		'//        "models": [ ...the array below... ]',
		"//      }",
		"//",
		"// 3. Turn on chat.agentHost.byokModels.enabled and",
		"//    chat.agentHost.byokModels.directEndpoints.enabled in your User settings",
		"//    (not Remote or Workspace settings), then start a Copilot harness session.",
		"//",
		"// Don't add modelOptions, requestHeaders or streaming to these entries: any of",
		"// them keeps a model off remote agent hosts. Remove models you don't want.",
		JSON.stringify(models, null, 2),
		"",
	].join("\n");
}

export interface SetupDependencies {
	secrets: vscode.SecretStorage;
	/** Make sure the endpoint is listening and return its loopback base URL, e.g. `http://127.0.0.1:41870`, or `undefined` if the user declined. */
	ensureRunning(): Promise<string | undefined>;
	listModels(): Promise<readonly LanguageModelChatInformation[]>;
}

/**
 * Walk the user through registering the endpoint as a Custom Endpoint
 * provider group, which is how a remote agent host can use it.
 */
export async function setupAgentEndpoint(deps: SetupDependencies): Promise<void> {
	let base: string | undefined;
	try {
		base = await deps.ensureRunning();
	} catch (err) {
		const message = err instanceof Error ? err.message : String(err);
		void vscode.window.showErrorMessage(`The Bedrock agent endpoint could not start: ${message}`);
		return;
	}
	if (!base) {
		return;
	}

	const models = await deps.listModels();
	if (models.length === 0) {
		void vscode.window.showErrorMessage(
			"No Bedrock models were discovered, so there is nothing to set up. Check your AWS configuration first.",
			"Show Configuration"
		).then((choice) => {
			if (choice) {
				void vscode.commands.executeCommand("bedrock.showConfiguration");
			}
		});
		return;
	}

	const route = await vscode.window.showQuickPick(
		[
			{
				label: "Loopback",
				description: "Recommended",
				detail: "The agent host calls 127.0.0.1 on the machine it runs on. Works when the agent host runs where this extension does: a Codespace, SSH, WSL or dev container.",
				external: false,
			},
			{
				label: "Forwarded URL",
				description: "Fallback",
				detail: "Use the port-forwarded public HTTPS address instead, for VS Code builds that only send public endpoints to remote hosts. The port must be forwarded with public visibility.",
				external: true,
			},
		],
		{ title: "How should the agent host reach the Bedrock endpoint?", ignoreFocusOut: true }
	);
	if (!route) {
		return;
	}

	let endpointBase = base;
	if (route.external) {
		const external = await vscode.env.asExternalUri(vscode.Uri.parse(base));
		endpointBase = external.toString(true);
		if (!endpointBase.startsWith("https://")) {
			void vscode.window.showWarningMessage(
				`The forwarded address (${endpointBase}) is not HTTPS, so remote agent hosts may not accept it. Use Loopback instead.`
			);
		}
	}

	const url = chatCompletionsUrl(endpointBase);
	const entries = buildEndpointModels(models, url);
	const key = await ensureEndpointKey(deps.secrets);
	await vscode.env.clipboard.writeText(key);
	logger.log(`[Agent Endpoint] Setup prepared ${entries.length} model(s) at ${url}`);

	const document = await vscode.workspace.openTextDocument({ language: "jsonc", content: setupDocument(entries, url) });
	await vscode.window.showTextDocument(document, { preview: false });

	const openModels = "Open Language Models";
	const copyModels = "Copy Models JSON";
	const choice = await vscode.window.showInformationMessage(
		`The agent endpoint's API key is on your clipboard. Add a Custom Endpoint group named "${ENDPOINT_GROUP_NAME}" with it, then replace its "models" with the ${entries.length} models in the document that just opened.`,
		openModels,
		copyModels
	);
	if (choice === openModels) {
		await vscode.commands.executeCommand("workbench.action.quickOpen", ">Chat: Manage Language Models");
		const next = await vscode.window.showInformationMessage(
			"When chatLanguageModels.json opens, replace the group's \"models\" with the Bedrock models.",
			copyModels
		);
		if (next === copyModels) {
			await vscode.env.clipboard.writeText(JSON.stringify(entries, null, 2));
		}
	} else if (choice === copyModels) {
		await vscode.env.clipboard.writeText(JSON.stringify(entries, null, 2));
	}
}
