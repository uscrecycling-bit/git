# Perspective 5.13.1（本地静态资源）

SQRC看盘期权大单 / 暗池成交表使用 Perspective 做排序、筛选、透视和增量更新。
资源全部放在本目录，页面不走外网 CDN，Tailscale 手机访问也能打开。

- 版本：`5.13.1`（`VERSION`）
- 来源：FINOS Perspective 的后续发行 `@perspective-dev/*`（仓库 https://github.com/finos/perspective 现转到 perspective-dev）
- 许可：Apache-2.0，见 `LICENSE.md`
- 只收录 Datagrid，不含 charts / workspace，减小体积
- 路径保持 npm CDN 布局，这样 `perspective.js` 能按相对路径找到 wasm：
  - `client/dist/cdn/perspective.js` → `client/dist/wasm/*.wasm`
  - `server/dist/wasm/perspective-server.wasm` 与 `perspective-server.memory64.wasm`
  - `viewer/dist/cdn/perspective-viewer.js` → `viewer/dist/wasm/perspective-viewer.wasm`
  - `viewer-datagrid/dist/cdn/perspective-viewer-datagrid.js`

Windows 窗口更新脚本按 `windows/window-files.txt` 逐个下载这些文件。
