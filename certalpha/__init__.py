"""CertAlpha — AI 驱动因子挖掘智能体（北大金融AI智能体大赛参赛作品）.

模块
----
- spec      : FactorSpec 数据合同（闭环五环节唯一读写结构）
- state_machine : 因子级显式状态机（转移表+历史留痕）
- llm_adapter   : LLM 调用适配层（OpenAI兼容/Scripted/Mock + HypothesisAgent）
- lookahead : 截断重算法前视检测器（信号泄漏自动拦截）
- prescreen : 廉价预筛（30s 内毙掉 90% 垃圾因子的第一道闸）
"""

__version__ = "0.1.0"
