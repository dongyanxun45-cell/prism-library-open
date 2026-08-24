# Third-Party Notices

Prism Library contains or depends on the following third-party components. The original project code is licensed under AGPL-3.0; third-party components remain governed by their own licenses.

| 组件 | 当前验证版本 | 许可证 | 用途 |
|---|---:|---|---|
| Python | 3.14.3 | PSF License | 应用运行时 |
| PyInstaller | 6.22.0 | GPL-2.0-or-later with bootloader exception | macOS 打包 |
| pywebview | 6.2.1 | BSD-3-Clause | macOS 原生 WebView 外壳 |
| pypdfium2 | 5.12.1 | BSD-3-Clause / Apache-2.0；另含依赖许可 | PDFium Python 绑定 |
| PDFium | 随 pypdfium2 发行 | BSD-3-Clause；另含第三方组件许可 | 文本提取与页面渲染 |
| PDF.js | 3.11.174 | Apache-2.0 | 本地 PDF 阅读器 |
| httpx | 0.28.1 | BSD-3-Clause | BYOK 云端 OCR / AI 请求 |
| mcp / mcp-types | 2.0.0 | MIT | Model Context Protocol integration |
| jieba | 0.42.1 | MIT | Chinese text segmentation |
| Pillow | 12.3.0 | HPND | PNG 编码 |
| NumPy | 2.5.2 | BSD-3-Clause；另含 vendored 组件许可 | Pillow/PDF 工具链依赖 |
| cryptography | 50.0.0 | Apache-2.0 OR BSD-3-Clause | 网络依赖链 |
| Click | 8.4.2 | BSD-3-Clause | 间接命令行依赖 |
| PyObjC | 构建环境版本 | MIT | macOS Cocoa 桥接 |

## 已移除的商业冲突依赖

PyMuPDF 采用 AGPL-3.0 或 Artifex 商业双许可。棱镜书库源码和当前 App 构建均已移除 PyMuPDF，改用宽松许可的 pypdfium2/PDFium；构建规格同时明确排除 `pymupdf` 与 `fitz`。

## Distribution notes

- Generate a complete dependency bill of materials from every distributed binary;
- Include the applicable BSD, Apache, MIT, MPL, HPND, PSF, PDF.js, and PDFium notices with binary distributions;
- 核对所有字体、图标、品牌素材和 MinerU 独立安装流程；
- 每次升级依赖后重新审计。

本文件是工程审计记录，不构成法律意见。
