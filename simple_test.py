#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""简单测试"""
import sys

print("Python版本:", sys.version)
print("开始测试...")

# 测试标准库
try:
    import hashlib
    print("✓ hashlib 导入成功")
    
    # 测试MD5
    h = hashlib.md5(b"test")
    print(f"✓ MD5测试: {h.hexdigest()}")
except Exception as e:
    print(f"✗ hashlib错误: {e}")

# 测试Crypto
try:
    from Crypto.Cipher import AES
    print("✓ Crypto 导入成功")
except ImportError as e:
    print(f"✗ Crypto未安装: {e}")
    print("  请运行: pip install pycryptodome")

# 测试cryptography
try:
    import cryptography
    print("✓ cryptography 导入成功")
except ImportError as e:
    print(f"✗ cryptography未安装: {e}")
    print("  请运行: pip install cryptography")

print("\n测试完成！")


