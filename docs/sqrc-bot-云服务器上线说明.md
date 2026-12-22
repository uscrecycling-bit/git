# SQRC 机器人 · 云服务器（Ubuntu）上线说明

适合不用 Windows、希望 24 小时在线的部署。全程只读：不下单、不连券商；Discord 令牌只放在服务器上。
同一个 Discord 令牌同一时间只能在一处运行：服务器上线后不要再开 GitHub 测试窗口。

## 0. 准备（你来做）
1. 租一台 Ubuntu 24.04 最小规格云服务器（1 vCPU / 1 GB 内存即可），记下 IP 和登录方式。付款由你操作。
2. Discord 开发者后台（https://discord.com/developers/applications）：
   - 选你的机器人 → Bot → 复制或重置 **Token**（只在服务器上输入，不要发到聊天里）。
   - 想直接打中文对话：同页打开 **Message Content Intent**。
3. Discord 里开启“开发者模式”（用户设置 → 高级），右键复制：**你的用户 ID**、**机器人用的频道 ID**；可选：一个私有频道 ID 用来归档报告。

## 1. 登录服务器，装基础软件
```bash
ssh root@你的服务器IP
apt update && apt install -y git python3 python3-venv
adduser --system --group --home /opt/sqrc sqrcbot
```

## 2. 下载仓库、装依赖
```bash
sudo -u sqrcbot git clone https://github.com/uscrecycling-bit/git.git /opt/sqrc/git
sudo -u sqrcbot python3 -m venv /opt/sqrc/venv
sudo -u sqrcbot /opt/sqrc/venv/bin/pip install -r /opt/sqrc/git/requirements.txt
sudo -u sqrcbot mkdir -p /opt/sqrc/git/.sqrc_bot_runtime
```

## 3. 写配置（令牌只在这里输入）
```bash
mkdir -p /etc/sqrc
nano /etc/sqrc/discord-bot.env
```
内容（每行一个，不要加引号）：
```
SQRC_DISCORD_BOT_TOKEN=你的令牌
SQRC_DISCORD_USER_IDS=你的用户ID
SQRC_DISCORD_CHANNEL_IDS=频道ID
SQRC_DISCORD_MESSAGE_CONTENT_ENABLED=true
```
（可选）`SQRC_DISCORD_REPORT_CHANNEL_ID=私有归档频道ID`
（可选）`SQRC_DISCORD_PUBLIC_REPLIES=true`：查询结果公开发在频道里，群友都能看见（默认只有提问者看得到）
群友也要能提问：把他们的 ID 用逗号加进 `SQRC_DISCORD_USER_IDS`（全部是只读查询）
```bash
chown root:root /etc/sqrc/discord-bot.env && chmod 600 /etc/sqrc/discord-bot.env
```

## 4. 安装为常驻服务（开机自启、崩溃自动重启）
```bash
cp /opt/sqrc/git/deploy/systemd/sqrc-discord.service /etc/systemd/system/
systemctl daemon-reload
systemctl enable --now sqrc-discord.service
systemctl status sqrc-discord.service
```

## 5. 每小时自动拉最新数据
```bash
echo '7 * * * * sqrcbot cd /opt/sqrc/git && git pull -q --ff-only' > /etc/cron.d/sqrc-pull
```
代码有更新时（如新命令），拉取后重启一次：`systemctl restart sqrc-discord.service`

## 6. 验收
- Discord 里：`/status`、`/trend MU`、`/analyze TSLA`；直接打“美光的趋势卡”“分析特斯拉”。
- 服务器上看日志：`journalctl -u sqrc-discord.service -f`
- 停止：`systemctl stop sqrc-discord.service`

不构成投资建议。
