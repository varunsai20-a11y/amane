import * as THREE from './vendor/three.module.min.js';

const states = Object.freeze({ IDLE: 0.65, LISTENING: 0.95, THINKING: 1.2,
    SPEAKING: 1.55, HAPPY: 1.8, ERROR: 0.35 });
const canvas = document.querySelector('#scene');
let renderer;
let material;
let geometry;
let scene;
let mesh;
let camera;
let adapter = null;
let frame = 0;
let drawn = 0;
let last = 0;
let stopped = false;
let disposed = false;
let resizeObserver;
let character = null;
let showingCharacter = false;
let modelGeneration = 0;
let loading = null;
let stagedCharacter = null;
let previewAngle = 0;
let previewZoom = 1;
let previewFace = false;
const previewTarget = new THREE.Vector3();
let presentation = { visible: false, reduceMotion: false, state: 'IDLE', accent: '#48cae4' };
let animationOptions = { idle: true, blink: true, expressions: true, gestures: true, intensity: 0.7 };
let speechSession = 0;
let speechFrame = -1;
let retiredSpeech = 0;

function presentSpeech(value) {
    if (stopped || !character) return false;
    if (value === null) {
        character.animation.speechOpening(0);
        if (presentation.visible && !document.hidden) reconcile();
        return true;
    }
    if (!value || typeof value !== 'object' || Array.isArray(value)) return false;
    const fields = Object.keys(value).length;
    if (fields === 1 && Number.isSafeInteger(value.end) && value.end > 0 && value.end <= speechSession) {
        retiredSpeech = Math.max(retiredSpeech, value.end);
        if (value.end === speechSession) presentSpeech(null);
        return true;
    }
    const { session, frame: position, opening } = value;
    if (fields !== 3 || !showingCharacter || !presentation.visible || presentation.reduceMotion || document.hidden ||
        !Number.isSafeInteger(session) || session <= 0 || !Number.isSafeInteger(position) || position < 0 ||
        !Number.isFinite(opening) || opening < 0 || opening > 1 ||
        session <= retiredSpeech || session < speechSession ||
        (session === speechSession && position <= speechFrame)) return false;
    speechSession = session;
    speechFrame = position;
    const name = character.animation.mouthActive[0];
    if (!name) return false;
    if (frame) character.animation.setMouthWeights({ [name]: opening });
    else {
        character.animation.speechOpening(opening);
        reconcile();
    }
    return true;
}

function configureAnimation(options) {
    if (stopped || !options || ['idle', 'blink', 'expressions', 'gestures'].some(
        key => typeof options[key] !== 'boolean') ||
        !Number.isFinite(options.intensity) || options.intensity < 0 || options.intensity > 1) return false;
    animationOptions = {
        idle: options.idle, blink: options.blink, expressions: options.expressions,
        gestures: options.gestures, intensity: options.intensity,
    };
    character?.animation.configure(animationOptions, presentation.reduceMotion);
    reconcile();
    return true;
}

function previewAnimation(kind, name) {
    if (stopped || !showingCharacter || !presentation.visible || document.hidden) return false;
    if (kind === 'expression') return character.animation.previewExpression(name);
    if (kind === 'gesture') return character.animation.playGesture(name);
    return false;
}

function draw() {
    if (stopped) return;
    const { clientWidth: width, clientHeight: height } = canvas;
    const w = Math.max(1, width);
    const h = Math.max(1, height);
    const ratio = Math.min(window.devicePixelRatio || 1, 1.5, 768 / Math.max(w, h));
    if (canvas.width !== Math.floor(w * ratio) || canvas.height !== Math.floor(h * ratio)) {
        renderer.setPixelRatio(ratio);
        renderer.setSize(w, h, false);
    }
    camera.aspect = w / h;
    if (showingCharacter) {
        const { center, size } = character;
        previewTarget.copy(center);
        if (previewFace) {
            character.vrm.humanoid.getRawBoneNode('head').getWorldPosition(previewTarget);
            previewTarget.y += size.y * 0.055;
        }
        const halfHeight = previewFace ? size.y * 0.12 / Math.min(1, camera.aspect)
            : Math.max(size.y / 2, size.x / (2 * camera.aspect));
        const distance = (halfHeight * 1.16 / Math.tan(THREE.MathUtils.degToRad(camera.fov / 2))
            + Math.max(size.x, size.z) / 2) / previewZoom;
        camera.position.set(previewTarget.x + distance * Math.sin(previewAngle), previewTarget.y,
                            previewTarget.z + distance * Math.cos(previewAngle));
        camera.lookAt(previewTarget);
    }
    camera.updateProjectionMatrix();
    renderer.render(scene, camera);
    drawn++;
}

function pause() {
    cancelAnimationFrame(frame);
    frame = 0;
    last = 0;
}

function animate(now) {
    frame = 0;
    if (stopped || !presentation.visible || presentation.reduceMotion || document.hidden) return;
    if (presentation.limitFrameRate && last && now - last < 1000 / 30 - 0.2) {
        frame = requestAnimationFrame(animate);
        return;
    }
    const dt = last ? Math.min((now - last) / 1000, 0.05) : 0;
    last = now;
    if (!showingCharacter) {
        mesh.rotation.y += dt * states[presentation.state];
        mesh.rotation.x = 0.38 + 0.13 * Math.sin(mesh.rotation.y);
    } else {
        character.animation.step(dt);
    }
    draw();
    frame = requestAnimationFrame(animate);
}

function reconcile() {
    pause();
    if (stopped || !presentation.visible || document.hidden) return;
    draw();
    if (!presentation.reduceMotion && (!showingCharacter || character.animation.continuous)) {
        frame = requestAnimationFrame(animate);
    }
}

function resetPose() {
    if (!stopped) mesh.rotation.set(0.38, 0.35, 0);
}

function cancelLoad() {
    modelGeneration++;
    loading?.abort();
    loading = null;
    if (stagedCharacter) {
        stagedCharacter.disposeCharacter(stagedCharacter.vrm.scene);
        stagedCharacter = null;
    }
}

function clearModel() {
    cancelLoad();
    if (character) {
        character.disposeCharacter(character.vrm.scene);
        character = null;
    }
    showCharacter(false);
}

function showCharacter(enabled) {
    if (!enabled) character?.animation.speechOpening(0);
    showingCharacter = enabled === true && !!character;
    if (character) character.vrm.scene.visible = showingCharacter;
    if (mesh) mesh.visible = !showingCharacter;
    if (camera && !showingCharacter) {
        camera.position.set(0, 0, 6.8);
        camera.rotation.set(0, 0, 0);
    }
    reconcile();
}

function setView(angle, zoom, face = false) {
    if (!Number.isFinite(angle) || !Number.isFinite(zoom) || Math.abs(angle) > Math.PI ||
        zoom < 0.65 || zoom > 1.8 || typeof face !== 'boolean') return;
    previewAngle = angle;
    previewZoom = zoom;
    previewFace = face;
    reconcile();
}

async function loadModel(token, retainPrevious = false) {
    if (stopped || typeof token !== 'string' || !/^[0-9a-f]{32}$/.test(token)) return;
    if (retainPrevious) cancelLoad();
    else clearModel();
    const generation = modelGeneration;
    const controller = loading = new AbortController();
    try {
        const module = await import('./vrm_scene.js');
        if (stopped || generation !== modelGeneration) return;
        const response = await fetch(`./model/${token}.vrm`, { signal: controller.signal, cache: 'no-store' });
        if (!response.ok) throw new Error('Local model request rejected');
        const model = await module.loadCharacter(await response.arrayBuffer(), { enableMouth: true });
        if (stopped || generation !== modelGeneration) {
            module.disposeCharacter(model.vrm.scene);
            return;
        }
        stagedCharacter = { ...model, token, disposeCharacter: module.disposeCharacter };
        console.info(`AMANE_MODEL_READY:${token}`);
    } catch (error) {
        if (!stopped && generation === modelGeneration) {
            if (!retainPrevious) clearModel();
            console.error('VRM load: ' + error.message);
            console.error(`AMANE_MODEL_FAILED:${token}`);
        }
    } finally {
        if (loading === controller) loading = null;
    }
}

function commitModel(token) {
    if (stopped || !stagedCharacter || stagedCharacter.token !== token) return;
    if (character) character.disposeCharacter(character.vrm.scene);
    character = stagedCharacter;
    stagedCharacter = null;
    previewAngle = 0;
    previewZoom = 1;
    previewFace = false;
    character.animation.configure(animationOptions, presentation.reduceMotion);
    character.animation.setState(presentation.state);
    scene.add(character.vrm.scene);
    showCharacter(true);
    // Compile the committed model before the first visible frame.
    if (!presentation.visible) draw();
}

function dispose() {
    if (disposed) return;
    disposed = stopped = true;
    clearModel();
    pause();
    resizeObserver?.disconnect();
    canvas.removeEventListener('webglcontextlost', onContextLost);
    document.removeEventListener('visibilitychange', reconcile);
    window.removeEventListener('pagehide', dispose);
    scene?.clear();
    geometry?.dispose();
    material?.dispose();
    renderer?.dispose();
    renderer = scene = mesh = camera = geometry = material = resizeObserver = null;
}

function onContextLost() {
    dispose();
    console.error('AMANE_SCENE_CONTEXT_LOST');
}

function update(value) {
    if (stopped || !value || typeof value.visible !== 'boolean' ||
        typeof value.reduceMotion !== 'boolean' || typeof value.state !== 'string' ||
        (value.limitFrameRate !== undefined && typeof value.limitFrameRate !== 'boolean') ||
        !Object.hasOwn(states, value.state) || typeof value.accent !== 'string' ||
        !/^#[0-9a-f]{6}$/i.test(value.accent)) return false;
    presentation = value;
    if (!value.visible || value.reduceMotion) character?.animation.speechOpening(0);
    character?.animation.configure(animationOptions, value.reduceMotion);
    character?.animation.setState(value.state);
    material.color.set(value.accent);
    material.emissive.set(value.state === 'ERROR' ? '#5e1528' : '#08101a');
    material.emissiveIntensity = value.state === 'SPEAKING' ? 1.2 : 0.55;
    reconcile();
    return true;
}

try {
    renderer = new THREE.WebGLRenderer({ canvas, alpha: true, antialias: false, powerPreference: 'low-power' });
    renderer.setClearColor(0x000000, 0);
    scene = new THREE.Scene();
    camera = new THREE.PerspectiveCamera(34, 1, 0.1, 20);
    camera.position.z = 6.8;
    geometry = new THREE.IcosahedronGeometry(1, 1);
    material = new THREE.MeshStandardMaterial({ color: presentation.accent, flatShading: true,
        roughness: 0.48, metalness: 0.15 });
    mesh = new THREE.Mesh(geometry, material);
    resetPose();
    scene.add(mesh, new THREE.HemisphereLight(0xe4f8ff, 0x454873, 2.0));
    const key = new THREE.DirectionalLight(0xfff1e1, 3.0);
    key.position.set(3, 4, 5);
    scene.add(key);
    const context = renderer.getContext();
    const debug = context.getExtension('WEBGL_debug_renderer_info');
    adapter = debug ? context.getParameter(debug.UNMASKED_RENDERER_WEBGL) : null;
    canvas.addEventListener('webglcontextlost', onContextLost);
    document.addEventListener('visibilitychange', reconcile);
    window.addEventListener('pagehide', dispose, { once: true });
    resizeObserver = new ResizeObserver(() => {
        if (!stopped && presentation.visible && !document.hidden) draw();
    });
    resizeObserver.observe(canvas);
    draw();
    Object.defineProperty(window, 'amaneScene', { value: Object.freeze({
        update,
        resetPose,
        dispose,
        loadModel,
        clearModel,
        cancelLoad,
        commitModel,
        showCharacter,
        setView,
        configureAnimation,
        previewAnimation,
        presentSpeech,
        inspect: () => ({ drawn, animating: !!frame, disposed, adapter, clearAlpha: renderer?.getClearAlpha() ?? 0,
            mode: showingCharacter ? 'vrm' : 'mesh', geometries: renderer?.info.memory.geometries ?? 0,
            textures: renderer?.info.memory.textures ?? 0, programs: renderer?.info.programs.length ?? 0,
            calls: renderer?.info.render.calls ?? 0, triangles: renderer?.info.render.triangles ?? 0,
            visible: presentation.visible, reduceMotion: presentation.reduceMotion,
            state: presentation.state, accent: presentation.accent,
            speechSession, speechFrame, animation: character?.animation.inspect() ?? null }),
    }) });
    console.info('AMANE_SCENE_READY');
} catch {
    dispose();
    console.error('AMANE_SCENE_INIT_FAILED');
}
