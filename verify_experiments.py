"""
验证所有密码学实验文件是否可以正常运行
"""
import sys
import importlib.util

def check_module(module_name, package_name=None):
    """检查模块是否可用"""
    try:
        if package_name:
            __import__(package_name)
        else:
            __import__(module_name)
        return True
    except ImportError:
        return False

print("="*60)
print("检查依赖模块")
print("="*60)

# 检查标准库
modules = {
    'hashlib': ('hashlib', None),
    'time': ('time', None),
    'os': ('os', None),
}

# 检查第三方库
third_party = {
    'Crypto': ('Crypto', 'pycryptodome'),
    'cryptography': ('cryptography', 'cryptography'),
}

all_ok = True

print("\n标准库模块:")
for name, (module, _) in modules.items():
    if check_module(module):
        print(f"  ✓ {name}")
    else:
        print(f"  ✗ {name} (缺失)")
        all_ok = False

print("\n第三方库:")
for name, (module, package) in third_party.items():
    if check_module(module, package):
        print(f"  ✓ {name}")
    else:
        print(f"  ✗ {name} (需要安装: pip install {package})")
        all_ok = False

print("\n" + "="*60)
if all_ok:
    print("所有依赖已安装，可以运行实验文件")
    print("\n可以运行以下命令测试:")
    print("  python hash_function.py")
    print("  python symmetric_crypto.py")
    print("  python public_key_crypto.py")
    print("  python digital_signature.py")
else:
    print("部分依赖缺失，请先安装:")
    print("  pip install -r crypto_requirements.txt")
print("="*60)

