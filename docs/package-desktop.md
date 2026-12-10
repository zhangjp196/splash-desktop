# 桌面应用的打包

本项目的桌面应用有两个前端，只用其中一个：

- **`macos/`（本项目的前端，唯一使用）** — 目标 `SplashDesktop`，bundle 名
  “Splash Desktop”，产物 `dist/Splash-Desktop-<version>.dmg`。带本项目的散热
  面板与风扇/温度读数、专家优先级、预填充占空比、长对话压缩等面板。
- **`app/`（上游 incoai/splash 的前端，不使用）** — 目标 `Splash`，产物
  `dist/Splash-<version>.dmg`。`make dmg` / `dev/tools/package_app.py` 构建的是
  它，与本项目的面板不一致，不要用它出包。

## 打包步骤

两步：先构建运行时，再用本项目的打包脚本把它装进 `Splash Desktop.app`。

```sh
VERSION=2.1.0
make package RELEASE_VERSION=$VERSION
.venv/bin/python dev/tools/package_dmg.py --version $VERSION
```

`make package` 写出运行时归档
`dist/splash-<version>-arm64-macos26.tar.gz`；`package_dmg.py` 默认读取这一份，
把 `install/`、`server/`、`engine/`、`python/` 和 `release.json` 复制进包的
`Contents/Resources/runtime/`，因此 DMG 自包含，首次运行只下载用户选的模型。

产出：

```
dist/Splash Desktop.app
dist/Splash-Desktop-<version>.dmg
```

`package_dmg.py` 的其余开关：`--archive FILE` 指定别处的运行时归档，
`--runtime DIR` 用已展开的运行时目录，`--no-build` 复用现有 swift build，
`--app-only` 只出 app 不出 DMG，`--overlay-source` 用本检出的 `install/`
和 `server/`。

## 校验

```sh
codesign -v --deep --strict "dist/Splash Desktop.app"
"dist/Splash Desktop.app/Contents/Resources/runtime/engine/splash" families
shasum -a 256 "dist/Splash-Desktop-<version>.dmg"
```

`families` 列出各模型支持的 KV 格式，应当看到 `Qwen4-35B-A3B` 的
`kv_formats` 为 `["int8","bf16","nvfp4"]`。

镜像为临时签名、未公证，换一台 Mac 打开需在“系统设置 → 隐私与安全性”里选
“仍要打开”，或执行
`xattr -dr com.apple.quarantine "/Applications/Splash Desktop.app"`。

上游 `docs/package.md` 讲的是 `app/` 的发布流程（Sparkle appcast、公证等），
本项目不使用它。
