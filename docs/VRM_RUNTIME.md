# Checkpoint 3 VRM verification mode

The Experimental 3D Character tray action uses the same local WebEngine page, WebGL context and off-the-record profile as Experimental 3D Test Mesh. Turning either mode off restores the selected 2D renderer. The healthy host parks without continuous rendering. It retains at most one character so repeated switches do not recreate its GPU allocations. Explicit eviction, model replacement, or host shutdown disposes the character resources. A load failure or renderer failure restores 2D. The tray selection is session-only.

## Local test character

Seed-san is a verification character by VirtualCast, Inc., from [the official VRM specification repository](https://github.com/vrm-c/vrm-specification/tree/94e82dd346fa6cf0337c4421728640e5252dd38e/samples/Seed-san). The [pinned file](https://raw.githubusercontent.com/vrm-c/vrm-specification/94e82dd346fa6cf0337c4421728640e5252dd38e/samples/Seed-san/vrm/Seed-san.vrm) is 10,917,800 bytes and has SHA-256 `624d0d554bc205bbdc33e22a68a2c3c20edebb3e573011ead8878a65e5329b23`. It uses the [VRM Public License 1.0](https://vrm.dev/en/licenses/1.0/index). The embedded settings require credit, permit avatar use by everyone and permit redistribution, including modified copies subject to the license. The model is stored locally and distribution is outside the approved scope.

To prepare an already acquired, approved local copy, run the following from the repository in PowerShell.

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
.\.pixi\envs\default\python.exe -m amane.avatar.character_store 'C:\path\to\Seed-san.vrm'
.\launch_amane.bat
```

The versioned record is stored in `%LOCALAPPDATA%\Amane\characters\seed-san-virtualcast\character.json` alongside the original `assets\model.vrm`. The record keeps provenance, license, capabilities, and optional reference-image and appearance fields separate from the original bytes.

## Browser runtime provenance

| Asset | Source | SHA-256 |
|---|---|---|
| `three-vrm.module.min.js` | MIT, [@pixiv/three-vrm 3.5.2](https://registry.npmjs.org/@pixiv/three-vrm/-/three-vrm-3.5.2.tgz) | `2b6deee1b3d4ea18483cc378c006b6a29bfa4cf3b138374fff0a1ca883bf34a5` |
| `THREE-VRM-LICENSE.txt` | MIT, same archive | `279ec82987aec7e72ecb9850bb704a87e352d577bc7581454c30f3551a88ea92` |
| `GLTFLoader.js` | MIT, [three 0.180.0](https://registry.npmjs.org/three/-/three-0.180.0.tgz) | `30531ae54b775554ef082d5e7621db4b04511c05b95b7aa5c539db5cbb7698ad` |
| `BufferGeometryUtils.js` | MIT, same archive | `018b6ec0dcbbaea7d68b02d8d1162ab37783b9dbd4cc85fdbc35506690a993ea` |

The archives were 574,591 and 7,750,248 bytes. Their verified npm integrity values are respectively `sha512-YC3T8WZvb18n1uzYS60I9WCc2kOJxWZ/Q0RfklFAg0nD3Dz/kvvEoCYfZj5idnJqOtbLUXZGXZF1KCXKUB2qHg==` and `sha512-o+qycAMZrh+TsE01GqWUxUIKR1AL0S8pq7zDkYOQw8GqfX8b8VoCKYUoHbhiX5j+7hr8XsuHDVU6+gkQJQKg9w==`. The pixiv bundle declares peer compatibility with Three.js >= 0.137. Local import specifiers were adjusted so all loaders share the bundled r180 core. The existing Three.js MIT license covers the loader utility files.

## Validation and containment

The library accepts local VRM 1.0 files as a bounded subset of GLB 2.0. It validates humanoid data, node hierarchy, skin and expression references, buffer and accessor bounds including sparse morph data, mesh indices, embedded PNG/JPEG images, textures and supported extensions. Limits include 24 MiB per file, 2 MiB JSON, 384 nodes, 150,000 submitted vertices, 200,000 source triangles, 48 materials, 24 embedded images, 2,048 pixels per image side, 16 Mi total decoded image pixels and eight million vertex/morph attribute combinations. These bounds limit parsing and decoded texture costs on the target laptop. External resources, VRM 0.x, embedded animations and extensions outside the allowlist are rejected. Shader passes and driver resources are measured separately.

Right-click Amane and open **Appearance Settings → Character Library**. **Import VRM** opens the native file picker and presents embedded attribution, permissions and resource counts before copying anything. The conservative import policy requires a recognized VRM Public License 1.0 URL, explicit avatar permission for everyone and no unverified additional license URL. Permissions are reported as embedded metadata. Independent profile copies require explicit redistribution permission and keep the source unchanged. Exact duplicate imports are rejected with a message directing the user to the existing profile. An explicit duplicate has its own managed model copy, so removing a profile cannot remove another profile’s asset.

**Preview on desktop** temporarily selects the model in the existing host and mirrors its frame in the library. Rotation, zoom and reset operate on that host. Closing the dialog restores the prior renderer unless **Activate** was selected. **Set as Startup Default** is explicit and does not change the current selection for a VRM. The existing **2D Artwork** tab retains its image-specific editing controls.

The handler exposes an exact random per-load URL for validated bytes and revokes it on completion, cancellation or failure. The renderer can resolve embedded image blobs within its own isolated origin. External resource identifiers, remote requests, navigations away from the renderer, downloads, popups, device permissions and unrelated filesystem requests are denied.

## Future editor capability contract

Inspect each model for humanoid bones, material properties, textures, morph targets, expressions, spring bones and constraints. These describe the asset. They do not grant general sculpting controls.

The four workflows remain separate. 2D artwork stays in its existing profile library. Existing VRM import will use the model’s declared capabilities. Manual and image-assisted creation require a rigged base with named deformation controls, compatible hair/clothing/accessory assets, editable skin/makeup/material variants, and limits for mutually interacting body and facial parameters. Image-assisted creation is intended to estimate and initialise those editable parameters for manual refinement, with reference association recorded separately from original model bytes. Presets and undo/redo should operate on appearance values, and a live preview should update the existing scene without rebuilding the browser host.

## Character animation

**Appearance Settings → Animation** controls idle motion and gaze, automatic blinking, facial expressions, procedural gestures and intensity. Expression and gesture previews use the visible companion and mirror it in the dialog. The preview list follows the loaded rig and selected morph bindings. Existing settings files inherit a 70% intensity and the lightweight animation features. Reduced motion restores the standing pose, clears expression weights and cancels gestures. Parking or hiding pauses animation time and submits no continuous frames. The mesh diagnostic and 2D renderers retain their own presentation paths.

The controller captures the model's standing-pose rotations once. Each frame applies bounded offsets from that base. The state pose and expression blend smoothly, a temporary preview takes priority over the state expression, and a new state cancels the outstanding preview or gesture. A brief happy reaction returns to the preceding pose. Blink and gaze pass through the pinned VRM expression manager, which applies its blink, look-at and mouth override rules. The humanoid, look-at, expression manager and node constraints update in VRM runtime order. Spring dynamics and animated material UVs are inactive during procedural updates.

Morph bindings are compacted and remapped per primitive. The selector admits blink, gaze and supported emotion presets under an 8 MiB packed-target estimate. The retained positional and normal deltas are evaluated in bounded CPU arrays and streamed into reusable vertex buffers. Three.js does not allocate array textures for these morphs. Source assets and unselected morphs remain available in the original VRM. Model-specific runtime bindings and material-only expressions are outside this animation subset.

### Playback-driven speech animation

**Appearance Settings → Animation** offers speech mouth movement, mouth intensity and local English and Japanese speech tests. The tests use fixed text and the existing subtitle display. The Japanese test supplies a fixed English translation to avoid calling Ollama. Reduced motion freezes the body and mouth. Disabling speech mouth movement independently leaves the other animation controls available.

The desktop speech path analyzes existing mono PCM on the speech worker in 20 ms RMS windows. A bounded noise floor, percentile normalization, attack/release smoothing and an immediate silence reset produce an opening weight. The existing sounddevice output uses a PortAudio callback for desktop speech. Its output-buffer DAC timestamp and current stream time are anchored to the monotonic clock. If usable DAC timestamps are unavailable, the estimate starts with reported device latency. Progress is limited to submitted frames. This estimates device presentation time and has additional Qt and WebEngine scheduling delay.

SAPI exports WAV without viseme events. The current VOICEVOX service exposes rendered, concatenated PCM with inserted pauses. Its ordinary synthesis path does not retain an audio query, and its speed/volume branch does not forward aligned mora timing. Both languages therefore use audio energy for opening. The Japanese analysis uses the synthesized normalized Japanese PCM. Translated subtitle text stays outside the renderer and has no role in animation.

Each renderer command carries a playback identity, frame cursor and bounded opening weight. Qt polls at up to about 30 Hz, keeps at most one update pending and resets on cancellation, end, reduced motion or hiding. A returning VRM uses the current cursor. The browser rejects obsolete identities, regressing cursors and out-of-range weights. Sound remains owned by the desktop audio output.

The bounded morph selector reserves one usable mouth opening, preferring `aa`, an authored `mouthOpen` or `jawOpen`, then an available standard vowel. Unsupported rigs keep their other animation. VRM expression override rules continue to govern the chosen opening. For future vowel-directed speech and custom characters, the rig should supply the five standard expression presets with independent mouth morphs and authored override rules. Persistent facial deformation should remain separate from these temporary weights.
