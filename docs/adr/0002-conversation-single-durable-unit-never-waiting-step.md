---
status: accepted
---

# Conversation 是唯一的持久化单元，Step 永不等待

Agent、Child，以及将来的工单和房间，都是同一种持久单元 Conversation。运行核心是"永不等待"的 Step 机：一次调用只做"必要时压缩、一次模型思考、派发工具"然后返回；工具结果、Child 的汇报、人的回答和定时触发都作为新的 Input 回来，触发下一个 Step。一个 Conversation 同一时间至多一个 Run，要并行做的事各是一个 Child。

## Considered Options

否决了"一个 Run 占一个长生命周期调用，用信号邮箱接收 Steer"的形态。它需要自己维护邮箱，并且让运行依赖日志保留期和服务端的超时。Step 机的代价是：Steer 要等当前这批工具调用结束才生效，每个 Step 多一次服务端往返。
