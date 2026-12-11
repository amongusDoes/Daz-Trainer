# Daz-Trainer (DaZ / Agent One)

Standalone autonomous QA Trainer & Coach bot for **Daz**, designed to run lightweight on **Altare.gg** (or any Python host).

## Environment Variables
- `TRAINER_BOT_TOKEN` (or `TELEGRAM_BOT_TOKEN`): Telegram bot token for DaZ Trainer
- `OWNER_IDS`: Comma-separated Telegram numeric user IDs
- `DATABASE_URL`: Same Neon PostgreSQL URL as Daz (shares learnings, providers, and auto-discovers Daz's URL)
- `TRAINING_CHAT_ID` (optional): Group chat ID (or type `train here` / `/train here` in the group)
- `TRAIN_AUTO_START`: `true` (default)

## Commands
- `/start`, `/status`, `/train here|start|stop|now|<seconds>`, `/providers`, `/addapi <base_url> [api_key] [model]`
- Or talk naturally in DM or group (mention `trainer` / reply).
