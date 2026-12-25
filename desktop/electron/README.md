# Wizza desktop window for Electron

For normal use, download the Windows .7z and open `Wizza Desktop.exe` at the top level. The archive includes Electron, Python and the CUDA runtime. Keep the `desktop` folder beside the launcher.

To rebuild on Windows x64, run `.\build.ps1` here with Node.js, npm and the .NET Framework compiler installed. This restores the pinned Electron runtime and builds the top-level launcher and the local launchers. The app uses the Studio assets, local models and `desktop/host.py` from the engine installation.

Open Wizza Dev Preview.exe or run npm run dev for CSS updates and idle renderer reloads. F5 reloads Studio and F12 opens DevTools. Restart for changes to the Electron main process, preload or Python controller. Wizza Desktop.exe runs the regular profile. The profiles use %APPDATA%\Wizza\ElectronPreview and %APPDATA%\Wizza\Electron. Browser and WebView2 histories stay separate.

The draggable top bar uses native Windows caption controls. Alt+Left and Alt+Right move between workspace views and chats. Finished replies show measured generation speed and output tokens. Hover over the metrics to see timing details.

The sliders icon at the far right of the header opens Settings. Telemetry and the local GPU shortcut open the same right panel with live engine metrics. Click the active header button again or press Escape to close. The reply footer measures the client stream. Telemetry shows the engine counters, including the final decode rate.

Generation contains per-model context caps for the next start, reasoning, sampling, max output, seed and system prompt presets. Auto keeps the hardware plan. Active shows the loaded context. Native Qwen4 35B models can select 512K or 1M (1,048,576 tokens) when the GGUF supports it. These settings stream KV data through system RAM and can increase memory use and latency. Restart the local engine to apply a change. The local advanced sampling fields are optional and omitted for external endpoints. Reset clears sampling and penalties while preserving output length, seed, reasoning, context and instructions. Connection manages the endpoint and credentials.

Run npm test for window checks with the isolated FrameTest profile. To test live inference as well, run npm test -- --chat-check with port 8090 free and Unsloth UD-Q3_K_XL selected. Only an engine started by the app has a stop control.
## LAN access for OpenCode
Start your local engine. In Settings > Connection, select its private IPv4 interface, generate a key or supply 24–256 printable non-space ASCII characters, and enable LAN access. Copy LAN URL and Copy API key separately to your OpenAI-compatible client. Use the loaded model ID. Leave the Desktop endpoint on localhost. The encrypted key can be reused after closing Desktop, but sharing starts off. Disable sharing before rotating the key.

The listener uses TCP 8091 on the selected address only. It forwards authenticated model listing, chat, completions and responses requests to Wizza on 127.0.0.1:8090. Request limit 16 MiB. Use only a trusted private network. HTTP does not encrypt traffic. Restrict firewall access to the client machine. No public port forwarding. Run node lan-test.cjs --live to check the gateway against a running local engine.
