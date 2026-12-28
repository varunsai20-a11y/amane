# Third-party notices

The source tree ships the following JavaScript components for the isolated character renderer. Both are MIT-licensed. The bundled copyright and license notices apply to the included software and modifications.

| Component | Pinned upstream package | Bundled notice |
|---|---|---|
| Three.js r180 | [three 0.180.0](https://registry.npmjs.org/three/-/three-0.180.0.tgz) | [Three.js license](src/amane/avatar/renderers/assets/vendor/LICENSE) |
| pixiv three-vrm | [@pixiv/three-vrm 3.5.2](https://registry.npmjs.org/@pixiv/three-vrm/-/three-vrm-3.5.2.tgz) | [three-vrm license](src/amane/avatar/renderers/assets/vendor/THREE-VRM-LICENSE.txt) |

The local loader, utility and VRM bundle use local import specifiers for the pinned Three.js module. The package archives were verified against their published SHA-512 integrity values and the vendored files were compared to those archives. [Renderer provenance](docs/VRM_RUNTIME.md)

Pixi, Conda and PyPI resolve the dependencies pinned by `pyproject.toml` and `pixi.lock`. Their binaries and packages are installed separately under their own terms. Voice packs, models, fonts, browser binaries and avatar artwork are not distributed in this tree. [External asset terms](docs/ASSETS.md)

The MIT notices above govern the named third-party components. No distribution license for the project-owned code is specified in this repository.
