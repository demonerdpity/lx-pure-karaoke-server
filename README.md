# lx-pure-karaoke-server

极简 K 歌后端，供桌面端同步 K 歌历史成绩与耳机延迟校准档案。

当前切片只包含：配置、SQLite（WAL）存储、Bearer Token 鉴权、健康检查、K 歌历史成绩同步 API、耳机延迟档案 API 与 Docker 部署文件。AI 人声分离 / 音高提取下一阶段接入，已预留配置项、`stem_cache` 表与 `app.state.ai_engine` 挂载点。

## 目录

```text
app/
  config.py     环境变量配置
  db.py         SQLite 建表与读写
  main.py       FastAPI 应用与路由
tests/
  test_api.py   接口单元测试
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
| `AI_MODEL` | `mdx_kara2` | 可选 `mdx_kara2` / `inst_hq3` / `off` |
| `MAX_CONCURRENCY` | `1` | AI 任务最大并发 |
| `MAX_CPU_THREADS` | `2` | AI 推理最大 CPU 线程 |
| `MAX_CACHE_GB` | `10` | stem 缓存上限（GB） |
| `IDLE_UNLOAD_SEC` | `120` | AI 模型空闲卸载秒数 |
| `MAX_UPLOAD_MB` | `60` | 上传大小上限（MB） |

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

- 配置：`Settings` 已包含 `AI_MODEL`、`MAX_CONCURRENCY`、`MAX_CPU_THREADS`、`MAX_CACHE_GB`、`IDLE_UNLOAD_SEC`、`MAX_UPLOAD_MB`。
- 存储：`stem_cache` 表已建好，字段满足后续缓存 LRU 与容量统计；`/api/v1/health` 已返回缓存占用。
- 应用：`create_app()` 中预留 `app.state.ai_engine`，下一阶段在此挂载分离 / 音高引擎。
