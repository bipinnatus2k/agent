---
status: accepted
---

# Brain 与 Hand 之间只做架构切分

Hand 是一次性的执行环境，只执行 Brain 交给它的动作；Hand 不带自己的模型循环。需要"用便宜的模型当手"时，创建一个使用便宜模型的 Child 来表达。

## Considered Options

否决了"Hand 内部自带 agent 循环、由便宜模型驱动"的方案：那样 Brain 不知道 Hand 做了什么，审批、记账和 Steer 都要在 Hand 里重做一遍，而能力上并没有多出什么。
