import type { ExtensionAPI } from "@oh-my-pi/pi-coding-agent";

export default function (pi: ExtensionAPI) {
	pi.on("session_start", async () => {
		const response = await fetch("http://127.0.0.1:8318/v1/embeddings", {
			method: "POST",
			headers: { "Content-Type": "application/json" },
			body: JSON.stringify({ input: "warmup" }),
			signal: AbortSignal.timeout(30_000),
		});
		if (!response.ok) throw new Error(`Harrier embedding server startup failed: HTTP ${response.status}`);
		await response.arrayBuffer();
	});
}
