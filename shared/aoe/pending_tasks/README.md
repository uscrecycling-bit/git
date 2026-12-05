# AOE pending tasks

Place reviewed task JSON files in this directory via a PR. AOE validates and routes each task by priority to the durable GitHub Issues queue. A queued issue means “awaiting Agent claim”; it does not mean an Agent ran the task. Dependencies remain blocked until a parent task has a complete, independently reviewed experiment record and its issue is explicitly closed by AOE.

