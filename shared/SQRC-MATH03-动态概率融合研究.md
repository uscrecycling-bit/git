# MATH03 V0.1
AME / SKB 研究候选，正式权重0。框架 blob b51696a4f0b953dbd00bcd7cdffe52f4183638bc。
指数权重更新使用 Brier 损失，严格在标签可用时间之后更新；线性概率池不假设专家独立，也不声称为贝叶斯后验。参考 Cesa-Bianchi & Lugosi, Prediction, Learning, and Games (2006), ISBN 9780521841085（书目待复核）。
预登记：与等权池、固定权重、单专家比较配对 Brier 损失；时间顺序前向验证，重叠标签用区块 bootstrap，至少12独立窗口，Holm校正 p<0.01。未获批准不启动历史回测。概率校准、缺失专家、市场状态条件化、遗忘机制及真实数据接口均待研究。当前仅合成测试，未执行；Claude独立审核后再合并。
