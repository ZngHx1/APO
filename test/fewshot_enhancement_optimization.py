from openai import OpenAI
from dotenv import load_dotenv
import os

# 基于示例增强优化法

# 加载环境变量
load_dotenv("../.env")

# 初始化OpenAI客户端
client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY"),
    base_url=os.getenv("OPENAI_BASE_URL")  
)

def fewshot_prompt_optimize(input_text):
    """
    示例增强优化法的核心实现
    通过自动添加高质量示例增强提示词的信息密度，引导模型生成更符合预期的输出
    
    参数:
    input_text: str - 当前输入的任务文本
    
    返回:
    tuple - (生成的增强提示词, 模型输出结果)
    """
    try:
        # 1. 定义简单示例库（输入-输出对）
        examples = [
            {"input": "电脑开机黑屏", "output": "排查步骤：1.检查电源；2.重启显示器；3.检测显卡"},
            {"input": "手机充电慢", "output": "排查步骤：1.换原装充电器；2.清理充电口；3.关后台应用"}
        ]
        
        # 2. 构建带示例的提示词模板
        prompt_template = "按示例格式完成故障诊断：\n"
        for idx, ex in enumerate(examples, 1):
            prompt_template += f"示例{idx}：输入：{ex['input']} 输出：{ex['output']}\n"
        prompt_template += f"输入：{input_text} 输出："
        
        # 3. 调用LLM生成结果
        response = client.chat.completions.create(
            model="qwen-plus",
            messages=[{"role": "user", "content": prompt_template}]
        )
        
        return prompt_template, response.choices[0].message.content
    except Exception as e:
        print(f"运行过程中出现错误: {e}")
        print("请确保已正确设置OpenAI API密钥，并检查网络连接。")
        return None, None



# 测试入口（可直接运行）
if __name__ == "__main__":
    print("=== 示例增强优化法示例 ===")
    
    # 基础示例
    test_input = "打印机卡纸"
    final_prompt, result = fewshot_prompt_optimize(test_input)
    print("\n基础示例：")
    print("生成提示词：", final_prompt)
    print("故障诊断输出：", result)
    

