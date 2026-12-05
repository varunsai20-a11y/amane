import * as THREE from './vendor/three.module.min.js';
import { GLTFLoader } from './vendor/GLTFLoader.js';
import { VRMLoaderPlugin } from './vendor/three-vrm.module.min.js';
import { CharacterAnimation, prepareMorphs } from './character_animation.js';

export async function loadCharacter(bytes, { enableMouth = false } = {}) {
    const urls = new Set();
    const manager = new THREE.LoadingManager();
    manager.setURLModifier(url => {
        if (!url.startsWith('blob:')) throw new Error('Only embedded textures are permitted');
        urls.add(url);
        return url;
    });
    const loader = new GLTFLoader(manager);
    loader.register(parser => new VRMLoaderPlugin(parser, { autoUpdateHumanBones: true }));
    try {
        const result = await loader.parseAsync(bytes, '');
        const vrm = result.userData.vrm;
        if (!vrm?.humanoid || !vrm.scene) {
            disposeCharacter(result.scene);
            throw new Error('VRM humanoid is missing');
        }
        vrm.humanoid.resetNormalizedPose();
        // VRM normalized bones start in the T-pose. Lower the upper arms for a
        // neutral standing pose while retaining the model's authored hand pose.
        vrm.humanoid.getNormalizedBoneNode('leftUpperArm').rotation.z = -Math.PI * 0.42;
        vrm.humanoid.getNormalizedBoneNode('rightUpperArm').rotation.z = Math.PI * 0.42;
        vrm.update(0);
        vrm.scene.traverse(object => {
            if (object.isSkinnedMesh) object.frustumCulled = false;
        });
        const animation = new CharacterAnimation(vrm, prepareMorphs(vrm, enableMouth));
        const bounds = new THREE.Box3().setFromObject(vrm.scene, true);
        const size = bounds.getSize(new THREE.Vector3());
        if (!Number.isFinite(size.length()) || size.y < 0.1 || size.y > 10 || size.x > 10 || size.z > 10) {
            disposeCharacter(vrm.scene);
            throw new Error('VRM scene bounds are invalid');
        }
        return { vrm, center: bounds.getCenter(new THREE.Vector3()), size, animation };
    } finally {
        for (const url of urls) URL.revokeObjectURL(url);
    }
}

export function disposeCharacter(root) {
    if (!root) return;
    root.removeFromParent();
    const geometries = new Set(), materials = new Set(), textures = new Set(), skeletons = new Set();
    const bitmaps = new Set();
    root.traverse(object => {
        if (object.geometry) geometries.add(object.geometry);
        if (object.skeleton) skeletons.add(object.skeleton);
        if (object.material) {
            for (const material of [object.material].flat()) materials.add(material);
        }
    });
    for (const material of materials) {
        for (const value of Object.values(material)) if (value?.isTexture) textures.add(value);
        for (const uniform of Object.values(material.uniforms ?? {})) {
            if (uniform?.value?.isTexture) textures.add(uniform.value);
        }
        material.dispose();
    }
    for (const texture of textures) {
        if (texture.image instanceof ImageBitmap) bitmaps.add(texture.image);
        texture.dispose();
    }
    for (const bitmap of bitmaps) bitmap.close();
    for (const skeleton of skeletons) skeleton.dispose();
    for (const geometry of geometries) geometry.dispose();
    root.clear();
}
