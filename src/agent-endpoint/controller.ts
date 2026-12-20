import * as vscode from "vscode";
import type { BedrockChatProvider } from "../providers/bedrock-chat.provider";
import { logger } from "../logger";
import { AgentEndpointServer } from "./server";
import {
	COPY_ENDPOINT_KEY_COMMAND,
	DEFAULT_ENDPOINT_PORT,
	ENDPOINT_ENABLED_SETTING,
	ENDPOINT_PORT_SETTING,
	ROTATE_ENDPOINT_KEY_COMMAND,
	SETUP_ENDPOINT_COMMAND,
	ensureEndpointKey,
	rotateEndpointKey,
	setupAgentEndpoint,
} from "./setup";

const SECTION = "languageModelChatProvider.bedrock";
const LOOPBACK = "127.0.0.1";

/**
 * Starts and stops the agent endpoint to follow its settings, and registers
 * its commands.
 */
export class AgentEndpointController implements vscode.Disposable {
	private readonly server: AgentEndpointServer;
	private readonly disposables: vscode.Disposable[] = [];
	/** Serializes start/stop so rapid setting changes cannot race. */
	private transition: Promise<void> = Promise.resolve();
	private runningPort: number | undefined;

	constructor(
		private readonly context: vscode.ExtensionContext,
		provider: BedrockChatProvider
	) {
		this.server = new AgentEndpointServer(
			{
				listModels: () => provider.listModels(),
				run: (model, messages, options, progress, token, overrides) =>
					provider.handleEndpointRequest(model, messages, options, progress, token, overrides),
			},
			() => ensureEndpointKey(context.secrets)
		);

		this.disposables.push(
			vscode.workspace.onDidChangeConfiguration((e) => {
				if (
					e.affectsConfiguration(`${SECTION}.${ENDPOINT_ENABLED_SETTING}`) ||
					e.affectsConfiguration(`${SECTION}.${ENDPOINT_PORT_SETTING}`)
				) {
					void this.sync();
				}
			}),
			vscode.commands.registerCommand(SETUP_ENDPOINT_COMMAND, () =>
				setupAgentEndpoint({
					secrets: context.secrets,
					ensureRunning: () => this.ensureRunning(),
					listModels: () => provider.listModels(),
				})
			),
			vscode.commands.registerCommand(COPY_ENDPOINT_KEY_COMMAND, async () => {
				await vscode.env.clipboard.writeText(await ensureEndpointKey(context.secrets));
				void vscode.window.showInformationMessage("The Bedrock agent endpoint's API key is on your clipboard.");
			}),
			vscode.commands.registerCommand(ROTATE_ENDPOINT_KEY_COMMAND, async () => {
				const rotate = "Rotate Key";
				const choice = await vscode.window.showWarningMessage(
					"Rotate the agent endpoint's API key? Clients using the current key stop working until you update the Custom Endpoint group's API key.",
					{ modal: true },
					rotate
				);
				if (choice !== rotate) {
					return;
				}
				await vscode.env.clipboard.writeText(await rotateEndpointKey(context.secrets));
				void vscode.window.showInformationMessage(
					"The new API key is on your clipboard. Update it in Chat: Manage Language Models."
				);
			})
		);

		void this.sync();
	}

	private enabled(): boolean {
		return vscode.workspace.getConfiguration(SECTION).get<boolean>(ENDPOINT_ENABLED_SETTING) === true;
	}

	private configuredPort(): number {
		const port = vscode.workspace.getConfiguration(SECTION).get<number>(ENDPOINT_PORT_SETTING);
		return typeof port === "number" && Number.isInteger(port) && port > 0 && port < 65536 ? port : DEFAULT_ENDPOINT_PORT;
	}

	/** Bring the server in line with the settings. */
	private sync(): Promise<void> {
		this.transition = this.transition.then(async () => {
			const wanted = this.enabled() ? this.configuredPort() : undefined;
			if (wanted === this.runningPort && (wanted === undefined || this.server.listening)) {
				return;
			}
			await this.server.stop();
			this.runningPort = undefined;
			if (wanted === undefined) {
				return;
			}
			try {
				await this.server.start(wanted, LOOPBACK);
				this.runningPort = wanted;
			} catch (err) {
				const code = (err as NodeJS.ErrnoException).code;
				const message =
					code === "EADDRINUSE"
						? `Port ${wanted} is already in use, so the Bedrock agent endpoint could not start. Choose another port.`
						: `The Bedrock agent endpoint could not start: ${err instanceof Error ? err.message : String(err)}`;
				logger.error("[Agent Endpoint] Failed to start", err);
				const changePort = "Change Port";
				void vscode.window.showErrorMessage(message, changePort).then((choice) => {
					if (choice) {
						void vscode.commands.executeCommand("workbench.action.openSettings", `${SECTION}.${ENDPOINT_PORT_SETTING}`);
					}
				});
			}
		});
		return this.transition;
	}

	/**
	 * Start the endpoint for setup, turning the setting on if needed, and return
	 * its loopback base URL, or `undefined` if the user declined.
	 */
	private async ensureRunning(): Promise<string | undefined> {
		if (!this.enabled()) {
			const enable = "Enable Endpoint";
			const choice = await vscode.window.showInformationMessage(
				"The Bedrock agent endpoint serves your Bedrock models to the Copilot harness when it runs on a remote agent host. It listens on 127.0.0.1 only and requires an API key. Enable it?",
				{ modal: true },
				enable
			);
			if (choice !== enable) {
				return undefined;
			}
			await vscode.workspace
				.getConfiguration(SECTION)
				.update(ENDPOINT_ENABLED_SETTING, true, vscode.ConfigurationTarget.Global);
		}
		await this.sync();
		if (!this.server.listening || this.server.port === undefined) {
			throw new Error(`It is not listening on port ${this.configuredPort()}. See the Bedrock Chat output channel.`);
		}
		return `http://${LOOPBACK}:${this.server.port}`;
	}

	dispose(): void {
		for (const d of this.disposables) {
			d.dispose();
		}
		void this.server.stop();
	}
}
