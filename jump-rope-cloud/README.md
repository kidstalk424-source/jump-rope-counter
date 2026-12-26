# AI 開叉跳計數（雲端版）

架構照企劃書：GitHub Pages 前端＋後端 API／Worker＋Google Drive 影片提取。

```
frontend/index.html   靜態網頁，上傳影片或貼 Drive 連結
backend/app.py        FastAPI 後端，非同步任務、狀態查詢、標註影片
backend/Dockerfile    後端部署用
```

## 部署步驟

### 1. 後端（Render 免費方案為例）
1. 把 `backend/` 推到 GitHub repo。
2. Render → New → Web Service → 連接 repo，Environment 選 Docker。
3. 部署完成會得到網址，例如 `https://jump-rope-api.onrender.com`，
   開 `/health` 看到 `{"ok":true}` 就是活著。
   免費方案閒置會休眠，第一次請求要等約 1 分鐘喚醒。

### 2. 前端（GitHub Pages）
1. 把 `frontend/index.html` 裡的 API 網址改成後端網址
   （`window.API_BASE` 或直接改 `const API = ...` 那行）。
2. 推到 GitHub repo → Settings → Pages → Deploy from branch。
3. 得到 `https://<帳號>.github.io/<repo>/`，手機也能開。

### 3. Google Drive 影片
影片分享權限設「知道連結的人可檢視」，把連結貼到網頁即可。
注意：知道連結的人都能看學生影片，連結不要公開散布。

## 本機測試

```powershell
cd backend
pip install -r requirements.txt
uvicorn app:app --port 8000
```
前端直接開 `frontend/index.html`（API 預設指向 localhost:8000）。
