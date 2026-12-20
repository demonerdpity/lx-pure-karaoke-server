# lx-pure-karaoke-server

极简 K 歌后端，供桌面端同步 K 歌历史成绩与耳机延迟校准档案，并提供 AI 人声/伴奏分离、YIN 参考音高提取、异步 Stem Job 队列与磁盘 LRU 缓存。

## 目录

```text
app/
  config.py     环境变量配置
  db.py         SQLite 建表与读写（含 stem_cache CRUD）
  main.py       FastAPI 应用与路由
  pitch.py      YIN 基频检测 + 横向音条平滑
  separator.py  ONNX UVR-MDX-Net 推理 + Mid-Side 离线兜底
  stems.py      Stem Job 队列、FFmpeg 编解码与磁盘 LRU 缓存
tests/
  test_api.py   接口单元测试
  test_pitch.py 音高提取单元测试
  test_stems.py Stem 流程 / 缓存 / LRU 单元测试
Dockerfile
docker-compose.yml
requirements.txt
.env.example
```

## 配置

| 环境变量 | 默认值 | 说明 |
| --- | --- | --- |
| `API_TOKEN` | 无（必填） | 客户端 `Authorization: Bearer <token>` 令牌 |
| `DATA_DIR` | `/data` | SQLite 数据目录，库文件为 `karaoke.db` |
| `AI_MODEL` | `inst_main` | 可选 `inst_main` / `mdx_kara2` / `inst_hq3` / `off` |
| `MAX_CONCURRENCY` | `1` | AI 任务最大并发 |
| `MAX_CPU_THREADS` | `2` | AI 推理最大 CPU 线程 |
| `MAX_CACHE_GB` | `10` | stem 缓存上限（GB） |
| `IDLE_UNLOAD_SEC` | `120` | AI 模型空闲卸载秒数 |
| `MAX_UPLOAD_MB` | `60` | 上传大小上限（MB） |
| `MODEL_URL` | 无 | 可选；模型文件缺失时首次分离自动下载的 URL |

## AI 模型准备

ONNX 模型文件放在 `<DATA_DIR>/models/` 下（Docker 默认即 `/data/models/`）：

- `mdx_kara2`：`/data/models/UVR_MDXNET_KARA_2.onnx`（输出人声，`accompaniment = mix - vocals`）
- `inst_main`：默认按需下载 UVR-MDX-NET-Inst_Main.onnx（约 53 MB，输出伴奏），校验 SHA-256 8ab401dfe4a548b87deb64f975294bd56ff946aa32903f53b4b24bb13b2cce1e。内置 CREPE Small，音高缓存 v5；旧伴奏仍可播放，强制重新生成时使用新模型。
- `inst_hq3`：`/data/models/UVR-MDX-NET-Inst_HQ_3.onnx`（输出伴奏，`vocals = mix - instrumentation`）

也可以设置环境变量 `MODEL_URL`（直接指向 `.onnx` 文件 URL），模型文件不存在时会在首次分离任务中自动下载到上述路径。

- 非默认模型文件缺失且未设置 `MODEL_URL`、本机未安装 `onnxruntime`，或 `AI_MODEL=off` 时，自动降级为纯 numpy/scipy 的 Mid-Side 轻量分离（150Hz 以下低频保留在伴奏轨，`vocals + accompaniment == mix`）。
- 推理按 `MAX_CPU_THREADS` 限制线程、`MAX_CONCURRENCY` 限制任务并发；模型会话空闲超过 `IDLE_UNLOAD_SEC` 秒后自动卸载释放内存，下次任务再懒加载。

## Docker 启动

```bash
cp .env.example .env
# 编辑 .env，替换 API_TOKEN
docker compose up -d --build
```

默认仅监听宿主机 `127.0.0.1:8080`，由 Nginx 对外反代；需要局域网直连可把 `docker-compose.yml` 的端口改为 `"8080:8080"`。数据持久化在 `karaoke-data` 卷的 `/data`。

```bash
curl http://127.0.0.1:8080/healthz
curl -H "Authorization: Bearer $API_TOKEN" http://127.0.0.1:8080/api/v1/health
```

## 本机运行与测试

```bash
python -m venv .venv
# 激活虚拟环境后：
pip install -r requirements.txt
export API_TOKEN=dev-token DATA_DIR=./data
uvicorn app.main:app --host 127.0.0.1 --port 8080
pytest
```

## API

除 `/healthz` 外，所有接口都需要 `Authorization: Bearer <API_TOKEN>`，失败返回 `401`。

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| `GET` | `/healthz` | 无鉴权存活检查，供 Docker healthcheck |
| `GET` | `/api/v1/health` | 健康信息（需鉴权） |
| `GET` | `/api/v1/records?since=<ms>&song_key=<opt>&limit=<opt>` | 增量拉取历史成绩 |
| `POST` | `/api/v1/records` | 按 `record_id` 写入历史成绩 |
| `DELETE` | `/api/v1/records/{record_id}` | 软删除，写入 `deleted=1` 墓碑 |
| `GET` | `/api/v1/latency-profiles` | 拉取全部延迟校准档案 |
| `PUT` | `/api/v1/latency-profiles/{profile_key}` | 按耳机指纹写入/更新档案 |
| `POST` | `/api/v1/stems/check` | 检查 stem 缓存是否就绪，命中则刷新 LRU 访问时间 |
| `POST` | `/api/v1/stems/prepare` | 上传音频提交异步分离任务（multipart） |
| `GET` | `/api/v1/stems/jobs/{job_id}` | 查询分离任务状态、阶段与进度 |
| `GET` | `/api/v1/stems/{stem_key}/{asset}` | 下载分离产物（三件套之一） |

### 健康检查

`GET /api/v1/health` 返回：

```json
{
  "ok": true,
  "version": "0.1.0",
  "model": "mdx_kara2",
  "cache_used_bytes": 0,
  "max_cache_bytes": 10737418240,
  "record_count": 0
}
```

`record_count` 只统计未删除记录，`cache_used_bytes` 为 `stem_cache.size_bytes` 之和。

### 同步历史成绩

`POST /api/v1/records` 请求体：

```json
{
  "record_id": "rec-001",
  "song_key": "song-a",
  "title": "晴天",
  "artist": "周杰伦",
  "album": "叶惠美",
  "total_score": 9321.5,
  "pitch_score": 9100,
  "rhythm_score": 9543,
  "grade": "SS",
  "duration_ms": 269000,
  "device_name": "Pixel 9",
  "device_os": "android",
  "sung_at": 1700000000000,
  "updated_at": 1700000001000
}
```

除 `record_id`、`updated_at` 外均有默认值。返回 `{"ok": true, "applied": true, "record": {...}}`。仅当新 `updated_at >=` 库内值时才覆盖（`applied=true`），旧数据写入会被忽略（`applied=false` 并返回库内当前记录）。

`GET /api/v1/records?since=0` 返回 `updated_at > since` 的记录（包含 `deleted=1` 墓碑）和 `server_time`：

```json
{"server_time": 1700000002000, "records": [{"record_id": "rec-001", "deleted": 0, "...": "..."}]}
```

`limit` 默认 `500`，范围 `1..1000`；`song_key` 可选精确过滤。客户端下次拉取可把 `since` 设为上次返回的 `server_time`。

`DELETE /api/v1/records/{record_id}` 将记录置为 `deleted=1` 并把 `updated_at` 刷新为更晚的服务端时间；记录不存在时也会创建一条墓碑，便于多端同步删除。旧 `updated_at` 的 `POST` 无法复活墓碑。

### 耳机延迟档案

`PUT /api/v1/latency-profiles/{profile_key}` 请求体：

```json
{
  "device_os": "android",
  "device_name": "Pixel 9",
  "transport": "bluetooth",
  "latency_ms": 185,
  "calibrated_by": "user-a"
}
```

返回 `{"ok": true, "profile": {..., "profile_key": "airpods-pro-2", "updated_at": 1700000003000}}`，`updated_at` 由服务端生成。`GET /api/v1/latency-profiles` 返回 `{"profiles": [...]}`。

### Stem 分离与音高提取

`stem_key` 必须匹配 `[A-Za-z0-9_-]{4,96}`（防路径穿越），否则返回 `400`。

- `POST /api/v1/stems/check` 请求体 `{"stem_key": "song_001"}`。命中返回 `{"ready": true, "urls": {...}}` 并刷新 LRU；未命中返回 `{"ready": false}`。
- `POST /api/v1/stems/prepare` 为 multipart 表单：`file`（音频文件，大小不得超过 `MAX_UPLOAD_MB`，超出返回 `413`）、`stem_key`、`song_key`、`duration_sec`。
  - 缓存已就绪时返回 `200`：`{"status": "ready", "progress": 100, "stem_key": "...", "urls": {...}}`；
  - 否则返回 `202`：`{"job_id": "...", "status": "queued", "progress": 0, "stem_key": "..."}`；同一 `stem_key` 在排队/处理中会复用现有 `job_id`。
- `GET /api/v1/stems/jobs/{job_id}` 返回 `job_id`、`stem_key`、`status`（`queued` / `processing` / `ready` / `failed`）、`stage`（`queued` → `decoding` → `separating` → `pitch` → `encoding` → `ready`）、`progress`（0..100）、`error`，完成后附带 `urls`。
- `GET /api/v1/stems/{stem_key}/{asset}` 仅允许 `asset` 为 `accompaniment.m4a`、`vocals.m4a`、`pitch.json`，返回文件并刷新 LRU 访问时间。两轨使用相同的 AAC 参数（44.1kHz / `-c:a aac -b:a 160k`）编码，避免采样漂移。

`pitch.json` 为紧凑 JSON：

```json
{"version":1,"sample_rate":44100,"hop_ms":20,"bars":[{"start_ms":0,"end_ms":1500,"midi":69.001}]}
```

缓存目录为 `<DATA_DIR>/stems/<stem_key>/`。当 `stem_cache.size_bytes` 总和超过 `MAX_CACHE_GB` 时，按 `last_accessed_at` 从旧到新淘汰对应目录与数据库记录。

## Nginx 反代示例

```nginx
server {
    listen 80;
    server_name karaoke.example.com;

    client_max_body_size 64m;

    location / {
        proxy_pass http://127.0.0.1:8080;
        proxy_http_version 1.1;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
        proxy_read_timeout 300s;
    }
}
```

## 下一阶段扩展点

- 配置：`Settings` 包含 `AI_MODEL`、`MAX_CONCURRENCY`、`MAX_CPU_THREADS`、`MAX_CACHE_GB`、`IDLE_UNLOAD_SEC`、`MAX_UPLOAD_MB`。
- 存储：`stem_cache` 表与 `Database` CRUD 方法已就绪；`/api/v1/health` 返回缓存占用与上限。
- 应用：`create_app()` 将 `StemManager` 挂载在 `app.state.ai_engine`，并在关闭时释放线程池与模型会话。
