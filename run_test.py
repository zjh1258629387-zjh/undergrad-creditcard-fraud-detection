"""运行测试并输出到文件"""
import sys
import io

# 重定向输出
output = io.StringIO()
sys.stdout = output

try:
    print("开始测试 hash_function.py...")
    import hash_function
    hash_function.main()
    print("\n测试完成！")
except Exception as e:
    print(f"错误: {e}")
    import traceback
    traceback.print_exc()

# 恢复输出并显示
sys.stdout = sys.__stdout__
result = output.getvalue()
print(result)

# 同时保存到文件
with open('test_output.txt', 'w', encoding='utf-8') as f:
    f.write(result)

print("\n结果已保存到 test_output.txt")


