import { VRMExpressionMorphTargetBind } from './vendor/three-vrm.module.min.js';

import { BufferAttribute, DynamicDrawUsage } from './vendor/three.module.min.js';

export const emotions = Object.freeze(['neutral', 'happy', 'sad', 'angry', 'relaxed', 'surprised']);
export const gestures = Object.freeze(['wave', 'nod', 'tilt', 'acknowledge']);
const eyes = ['blink', 'blinkLeft', 'blinkRight', 'lookLeft', 'lookRight', 'lookUp', 'lookDown'];
const blinks = ['blink', 'blinkLeft', 'blinkRight'];
const mouth = ['aa', 'mouthOpen', 'jawOpen', 'oh', 'ee', 'ih', 'ou'];
const maxMorphBytes = 8 * 1024 * 1024;
const defaultOptions = { idle: true, blink: true, expressions: true, gestures: true, intensity: 0.7 };
const statePoses = {
    IDLE: [0, 0, 0, 1, 'neutral', 0],
    LISTENING: [0.038, -0.025, 0.015, 0.4, 'neutral', 0],
    THINKING: [-0.022, 0.065, 0.085, 0.55, 'relaxed', 0.22],
    SPEAKING: [0.025, 0.016, -0.018, 0.85, 'happy', 0.23],
    HAPPY: [-0.02, 0, -0.032, 1, 'happy', 0.72],
    ERROR: [0.037, -0.025, 0.066, 0.4, 'sad', 0.32],
};
const poseBones = ['spine', 'chest', 'upperChest', 'neck', 'head',
    'rightUpperArm', 'rightLowerArm', 'rightHand'];
const clamp01 = weight => Math.min(1, Math.max(0, weight));

function components(attribute) {
    const result = new Float32Array(attribute.count * 3);
    for (let i = 0, j = 0; i < attribute.count; i++, j += 3) {
        result[j] = attribute.getX(i);
        result[j + 1] = attribute.getY(i);
        result[j + 2] = attribute.getZ(i);
    }
    return result;
}

function dynamicMorph(mesh, targets) {
    const geometry = mesh.geometry;
    const channels = [];
    for (const name of ['position', 'normal']) {
        if (!targets[name] || !geometry.attributes[name]) continue;
        const base = components(geometry.attributes[name]);
        const attribute = new BufferAttribute(base.slice(), 3).setUsage(DynamicDrawUsage);
        const deltas = targets[name].map(target => {
            const values = components(target);
            if (!geometry.morphTargetsRelative) {
                for (let i = 0; i < values.length; i++) values[i] -= base[i];
            }
            return values;
        });
        geometry.setAttribute(name, attribute);
        channels.push({ attribute, base, deltas });
    }
    return { channels, influences: mesh.morphTargetInfluences,
        last: new Float32Array(mesh.morphTargetInfluences.length) };
}

function applyMorphs(morphs) {
    let updated = 0;
    for (const { channels, influences, last } of morphs) {
        let changed = false;
        for (let index = 0; index < last.length; index++) {
            const weight = clamp01(influences[index]);
            if (Math.abs(weight - last[index]) > 0.0001) changed = true;
        }
        if (!changed) continue;
        updated++;
        for (let index = 0; index < last.length; index++) last[index] = clamp01(influences[index]);
        for (const { attribute, base, deltas } of channels) {
            const output = attribute.array;
            output.set(base);
            for (let index = 0; index < last.length; index++) {
                const weight = last[index];
                if (weight < 0.0001) continue;
                const delta = deltas[index];
                for (let i = 0; i < output.length; i++) output[i] += delta[i] * weight;
            }
            attribute.needsUpdate = true;
        }
    }
    return updated;
}

/**
 * Rebuild only selected bindings and compact their indices per geometry.
 * VRM binds for one expression may target primitives with different layouts.
 * Original asset bytes stay available for a future re-load with mouth enabled.
 */
export function prepareMorphs(vrm, enableMouth = false) {
    const expressions = vrm.expressionManager?.expressions ?? [];
    const geometries = new Map();
    const supported = new Set();
    const retained = [];
    let estimatedBytes = 0;
    let targetSlots = 0;
    vrm.scene.traverse(mesh => {
        const geometry = mesh.geometry;
        if (!geometry || !mesh.morphTargetInfluences) return;
        if (!geometries.has(geometry)) geometries.set(geometry, { meshes: [], indices: new Map() });
        geometries.get(geometry).meshes.push(mesh);
    });
    // Eyes and state expressions come first when a model exceeds the cost cap.
    const order = [...eyes, 'happy', 'sad', 'relaxed', 'angry', 'surprised', 'neutral',
        ...(enableMouth ? mouth : [])];
    for (const name of order) {
        if (enableMouth === true && mouth.includes(name) && mouth.some(key => supported.has(key))) continue;
        const expression = expressions.find(entry => entry.expressionName === name);
        if (!expression) continue;
        const bindings = expression.binds.filter(bind => bind instanceof VRMExpressionMorphTargetBind);
        const additions = new Map();
        let cost = 0;
        for (const bind of bindings) {
            for (const mesh of bind.primitives) {
                const geometry = mesh.geometry;
                const entry = geometries.get(geometry);
                if (!entry || entry.indices.has(bind.index)) continue;
                if (!additions.has(geometry)) additions.set(geometry, new Set());
                if (additions.get(geometry).has(bind.index)) continue;
                additions.get(geometry).add(bind.index);
                // Three r180 packs float RGBA texels with channels through the
                // highest available semantic (position, normal, color).
                const stride = geometry.morphAttributes.color ? 3 : geometry.morphAttributes.normal ? 2 : 1;
                const pixels = geometry.attributes.position.count * stride;
                const width = Math.min(2048, pixels);
                cost += width * Math.ceil(pixels / width) * 16 * entry.meshes.length;
            }
        }
        if (!bindings.length || estimatedBytes + cost > maxMorphBytes) continue;
        estimatedBytes += cost;
        supported.add(name);
        for (const [geometry, indices] of additions) {
            const entry = geometries.get(geometry);
            for (const index of indices) {
                entry.indices.set(index, entry.indices.size);
                targetSlots++;
            }
        }
        retained.push([expression, bindings]);
    }
    for (const expression of expressions) {
        for (const bind of [...expression.binds]) expression.deleteBind(bind);
    }
    for (const [geometry, { meshes, indices }] of geometries) {
        const selected = [...indices.keys()];
        geometry.morphAttributes = selected.length ? Object.fromEntries(
            Object.entries(geometry.morphAttributes).map(([name, values]) =>
                [name, selected.map(index => values[index])])
        ) : {};
        for (const mesh of meshes) {
            mesh.morphTargetInfluences = selected.length ? selected.map(() => 0) : undefined;
            mesh.morphTargetDictionary = undefined;
        }
    }
    for (const [expression, bindings] of retained) {
        for (const bind of bindings) {
            const groups = new Map();
            for (const mesh of bind.primitives) {
                const index = geometries.get(mesh.geometry)?.indices.get(bind.index);
                if (index === undefined) continue;
                if (!groups.has(index)) groups.set(index, []);
                groups.get(index).push(mesh);
            }
            for (const [index, primitives] of groups) {
                expression.addBind(new VRMExpressionMorphTargetBind({ index, primitives, weight: bind.weight }));
            }
        }
    }
    const streams = [];
    for (const [geometry, { meshes, indices }] of geometries) {
        if (!indices.size) continue;
        const targets = geometry.morphAttributes;
        geometry.morphAttributes = {};
        // Clone before any dynamic attributes are attached to the shared geometry.
        for (const mesh of meshes.slice(1)) mesh.geometry = geometry.clone();
        for (const mesh of meshes) streams.push(dynamicMorph(mesh, targets));
    }
    const cpuMorphBytes = streams.reduce((total, { channels, last }) =>
        total + last.byteLength + channels.reduce((bytes, { attribute, base, deltas }) =>
            bytes + attribute.array.byteLength + base.byteLength +
            deltas.reduce((count, delta) => count + delta.byteLength, 0), 0), 0);
    return { supported, estimatedBytes, targetSlots, streams, cpuMorphBytes };
}

export class CharacterAnimation {
    constructor(vrm, morphs, random = Math.random) {
        this.vrm = vrm;
        this.morphs = morphs;
        this.random = random;
        this.options = defaultOptions;
        this.bones = Object.fromEntries(poseBones.map(name => {
            const node = vrm.humanoid.getNormalizedBoneNode(name);
            return [name, node ? [node.rotation, node.rotation.x, node.rotation.y, node.rotation.z] : null];
        }));
        this.weights = Object.fromEntries(emotions.map(name => [name, 0]));
        this.motion = [0, 0, 0, 0];
        this.gestureMotion = [0, 0, 0, 0, 0];
        this.mouthWeights = Object.fromEntries(mouth.map(name => [name, 0]));
        this.mouthActive = mouth.filter(name => morphs.supported.has(name));
        if (vrm.expressionManager) {
            for (const name of this.mouthActive) {
                if (!vrm.expressionManager.mouthExpressionNames.includes(name)) {
                    vrm.expressionManager.mouthExpressionNames.push(name);
                }
            }
        }
        this.canBlink = blinks.some(name => morphs.supported.has(name));
        this.hasEmotions = emotions.some(name => morphs.supported.has(name));
        this.state = this.priorState = 'IDLE';
        this.time = this.entered = 0;
        this.nextBlink = this.blinkDelay();
        this.blinkWeight = this.yaw = this.pitch = 0;
        this.gesture = this.preview = null;
        this.reduced = false;
        this.updateTotal = this.updateCount = 0;
        this.morphTotal = this.morphFrames = 0;
    }

    get continuous() {
        const o = this.options;
        return !this.reduced && o.intensity > 0 && (
            o.idle || (o.blink && this.canBlink) || (o.expressions && this.hasEmotions) ||
            (o.gestures && (this.bones.head || this.bones.rightUpperArm)) ||
            this.mouthActive.some(name => this.mouthWeights[name] > 0)
        );
    }

    configure(options, reduced) {
        this.options = options;
        const becameStatic = reduced && !this.reduced;
        this.reduced = reduced;
        if (becameStatic || !this.continuous) this.restore();
        if (!options.gestures) this.gesture = null;
        if (!options.expressions) this.preview = null;
    }

    setState(state) {
        if (!Object.hasOwn(statePoses, state) || state === this.state) return;
        this.priorState = this.state === 'HAPPY' ? 'IDLE' : this.state;
        this.state = state;
        this.entered = this.time;
        this.preview = this.gesture = null;
        if (state === 'HAPPY') this.playGesture('acknowledge');
        if (state === 'SPEAKING') this.playGesture('nod');
        if (this.reduced) this.restore();
    }

    previewExpression(name) {
        if (!this.options.expressions || this.reduced || !emotions.includes(name) ||
            (name !== 'neutral' && !this.morphs.supported.has(name))) return false;
        this.preview = { name, until: this.time + 2.2 };
        return true;
    }

    playGesture(name) {
        if (!this.options.gestures || this.reduced || !gestures.includes(name) ||
            (name === 'wave' && (!this.bones.rightUpperArm || !this.bones.rightLowerArm)) ||
            (name !== 'wave' && !this.bones.head)) return false;
        this.gesture = { name, start: this.time, duration: name === 'wave' ? 1.9 : 0.95 };
        return true;
    }

    // Future playback only. This method is deliberately not exposed to the page
    // command interface in this checkpoint. An opted-in model can reserve mouth
    // morphs at load time. VRM's own override weights still apply.
    setMouthWeights(values) {
        if (!values || Object.keys(values).some(name => !this.mouthActive.includes(name) ||
                !Number.isFinite(values[name]) || values[name] < 0 || values[name] > 1)) return false;
        const sum = mouth.reduce((total, name) => total + (values[name] ?? 0), 0);
        for (const name of mouth) this.mouthWeights[name] = (values[name] ?? 0) / Math.max(1, sum);
        return true;
    }

    speechOpening(opening) {
        const name = this.mouthActive[0];
        if (!name) return false;
        this.setMouthWeights({ [name]: opening });
        this.vrm.expressionManager.setValue(name, opening);
        this.vrm.expressionManager.update();
        applyMorphs(this.morphs.streams);
        return true;
    }

    blinkDelay() { return 2.5 + 3.1 * this.random(); }

    bone(name, x = 0, y = 0, z = 0) {
        const base = this.bones[name];
        if (base) base[0].set(base[1] + x, base[2] + y, base[3] + z, base[0].order);
    }

    applyRig(dt) {
        const { humanoid, lookAt, expressionManager, nodeConstraintManager } = this.vrm;
        humanoid.update();
        if (lookAt) {
            lookAt.yaw = this.yaw;
            lookAt.pitch = this.pitch;
            lookAt.update(dt);
        }
        expressionManager?.update();
        const start = performance.now();
        if (applyMorphs(this.morphs.streams)) this.morphFrames++;
        this.morphTotal += performance.now() - start;
        nodeConstraintManager?.update();
    }

    restore() {
        for (const name of poseBones) this.bone(name);
        for (const name of [...emotions, ...eyes, ...mouth]) this.vrm.expressionManager?.setValue(name, 0);
        for (const name of emotions) this.weights[name] = 0;
        this.motion.fill(0);
        this.gestureMotion.fill(0);
        this.yaw = this.pitch = this.blinkWeight = 0;
        this.preview = this.gesture = null;
        this.setMouthWeights({});
        this.nextBlink = this.time + this.blinkDelay();
        this.applyRig(0);
    }

    step(dt) {
        if (this.reduced) return;
        const start = performance.now();
        dt = Math.min(0.05, Math.max(0, dt));
        this.time += dt;
        const time = this.time;
        const state = this.state === 'HAPPY' && time - this.entered >= 1.65 ? this.priorState : this.state;
        const pose = statePoses[state];
        const o = this.options;
        const gain = o.intensity;
        const smooth = 1 - Math.exp(-dt * 7);
        for (let index = 0; index < 4; index++) {
            const target = o.idle ? pose[index] : 0;
            this.motion[index] += (target - this.motion[index]) * smooth;
        }
        let nod = 0, tilt = 0, arm = 0, elbow = 0, hand = 0;
        if (this.gesture) {
            const phase = (time - this.gesture.start) / this.gesture.duration;
            if (phase >= 1) this.gesture = null;
            else {
                const envelope = Math.sin(Math.PI * phase) ** 2;
                switch (this.gesture.name) {
                    case 'wave':
                        arm = -0.75 * envelope;
                        elbow = -1.20 * envelope;
                        hand = 0.25 * envelope * Math.sin(phase * 17);
                        break;
                    case 'tilt': tilt = 0.14 * envelope; break;
                    case 'acknowledge': nod = 0.15 * envelope; tilt = -0.04 * envelope; break;
                    default: nod = 0.17 * envelope;
                }
            }
        }
        const offsets = this.gestureMotion;
        offsets[0] += (nod - offsets[0]) * smooth;
        offsets[1] += (tilt - offsets[1]) * smooth;
        offsets[2] += (arm - offsets[2]) * smooth;
        offsets[3] += (elbow - offsets[3]) * smooth;
        offsets[4] += (hand - offsets[4]) * smooth;
        const [headX, headY, headZ, motion] = this.motion;
        const breathe = Math.sin(time * 1.65) * motion;
        const sway = Math.sin(time * 0.73) * motion;
        this.bone('spine', gain * breathe * 0.021, 0, gain * sway * 0.022);
        this.bone('chest', gain * breathe * 0.024, gain * sway * 0.017);
        this.bone('upperChest', gain * breathe * 0.016);
        this.bone('neck', 0, gain * sway * 0.018);
        this.bone('head', gain * (headX + offsets[0] + breathe * 0.026),
            gain * (headY + 0.042 * motion * Math.sin(time * 0.54)),
            gain * (headZ + offsets[1] + sway * 0.029));
        this.bone('rightUpperArm', 0, 0, gain * offsets[2]);
        this.bone('rightLowerArm', 0, 0, gain * offsets[3]);
        this.bone('rightHand', gain * offsets[4], 0, gain * offsets[4] * 0.5);

        const manager = this.vrm.expressionManager;
        if (this.preview && time >= this.preview.until) this.preview = null;
        const expression = this.preview?.name ?? pose[4];
        for (const name of emotions) {
            const target = o.expressions && name === expression && this.morphs.supported.has(name)
                ? gain * (this.preview ? 0.92 : pose[5]) : 0;
            const weight = this.weights[name] + (target - this.weights[name]) * smooth;
            // VRM's "block" override applies even to a tiny nonzero weight.
            this.weights[name] = Math.abs(target - weight) < 0.001 ? target : clamp01(weight);
            manager?.setValue(name, this.weights[name]);
        }
        const blinkPhase = (time - this.nextBlink) / 0.19;
        if (blinkPhase >= 1) this.nextBlink = time + this.blinkDelay();
        this.blinkWeight = o.blink && blinkPhase > 0 && blinkPhase < 1
            ? Math.sin(Math.PI * blinkPhase) ** 1.6 : 0;
        for (const name of blinks) {
            manager?.setValue(name, name === 'blink' || !this.morphs.supported.has('blink') ? this.blinkWeight : 0);
        }
        const gazeScale = this.vrm.lookAt && o.idle ? gain * (state === 'LISTENING' ? 2 : 7) : 0;
        this.yaw += (gazeScale * Math.sin(time * 0.82) - this.yaw) * smooth;
        this.pitch += (gazeScale * (0.32 * Math.sin(time * 1.12) -
            (state === 'THINKING' ? 0.55 : 0)) - this.pitch) * smooth;
        for (const name of this.mouthActive) manager?.setValue(name, this.mouthWeights[name]);
        this.applyRig(dt);
        this.updateTotal += performance.now() - start;
        this.updateCount++;
    }

    inspect() {
        const head = this.bones.head?.[0];
        const arm = this.bones.rightUpperArm?.[0];
        return {
            time: this.time, state: this.state, head: head ? [head.x, head.y, head.z] : null,
            arm: arm?.z ?? null,
            blink: this.blinkWeight, yaw: this.yaw, pitch: this.pitch, weights: { ...this.weights },
            gesture: this.gesture?.name ?? null, preview: this.preview?.name ?? null,
            supported: [...this.morphs.supported], wave: !!(this.bones.rightUpperArm && this.bones.rightLowerArm),
            mouth: this.mouthActive, mouthWeights: { ...this.mouthWeights },
            targetSlots: this.morphs.targetSlots, estimatedMorphBytes: this.morphs.estimatedBytes,
            cpuMorphBytes: this.morphs.cpuMorphBytes ?? 0,
            updates: this.updateCount, meanUpdateMs: this.updateCount ? this.updateTotal / this.updateCount : 0,
            morphFrames: this.morphFrames, meanMorphMs: this.updateCount ? this.morphTotal / this.updateCount : 0,
        };
    }
}
