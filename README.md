# 智谱AI多会话智能助手
基于 Flask + LangChain + 智谱GLM 开发的企业级RAG智能助手，对标豆包交互体验

## 核心功能
- 🔐 账号密码登录验证
- 💬 多会话独立记忆（新建/切换/删除/清空）
- 📚 RAG本地知识库（支持TXT/PDF/Word/Excel/图片）
- 🤖 智能Agent（计算、日期、季节、知识库检索）
- 🎤 语音输入 + 语音播报
- 🌊 流式文字输出

## 技术栈
- 后端：Flask、LangChain
- AI：智谱GLM-4-Flash、RAG、Chroma向量库
- 前端：原生HTML/CSS/JS（豆包同款UI）

## 快速启动
1. 安装依赖：pip install -r requirements.txt
2. 配置.env文件（填写ZHIPU_API_KEY）
3. 运行：python ai_assistant.py
4. 访问：http://127.0.0.1:5000

## 登录账号
账号：admin  密码：123456（可在.env修改）