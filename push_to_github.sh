#!/bin/bash
# 推送到GitHub的脚本
# 使用方法: ./push_to_github.sh YOUR_GITHUB_TOKEN

set -e

REPO_URL="https://github.com/Billow330/superpoint_match_quantized_xnor.git"
BRANCH="xnor-matching"
TARGET_BRANCH="main"

cd /home/gaoft/superpoint

echo "═══════════════════════════════════════════════════════════"
echo "准备推送到GitHub"
echo "═══════════════════════════════════════════════════════════"
echo ""

# 检查是否有token参数
if [ -z "$1" ]; then
    echo "使用方法: $0 <YOUR_GITHUB_TOKEN>"
    echo ""
    echo "或者手动推送:"
    echo "git push https://YOUR_TOKEN@github.com/Billow330/superpoint_match_quantized_xnor.git $BRANCH:$TARGET_BRANCH"
    echo ""
    echo "获取Token:"
    echo "1. 访问 https://github.com/settings/tokens"
    echo "2. 点击 'Generate new token (classic)'"
    echo "3. 勾选 'repo' 权限"
    echo "4. 生成并复制token"
    exit 1
fi

TOKEN=$1

echo "✅ 检查Git状态..."
git status --short | head -10

echo ""
echo "✅ 检查提交历史..."
git log --oneline -3

echo ""
echo "✅ 推送代码到GitHub..."
echo "仓库: $REPO_URL"
echo "分支: $BRANCH -> $TARGET_BRANCH"
echo ""

# 使用token推送
git push https://${TOKEN}@github.com/Billow330/superpoint_match_quantized_xnor.git ${BRANCH}:${TARGET_BRANCH}

if [ $? -eq 0 ]; then
    echo ""
    echo "═══════════════════════════════════════════════════════════"
    echo "✅ 推送成功！"
    echo "═══════════════════════════════════════════════════════════"
    echo ""
    echo "查看代码: https://github.com/Billow330/superpoint_match_quantized_xnor"
    echo ""
else
    echo ""
    echo "═══════════════════════════════════════════════════════════"
    echo "❌ 推送失败"
    echo "═══════════════════════════════════════════════════════════"
    echo ""
    echo "请检查:"
    echo "1. Token是否正确"
    echo "2. Token是否有repo权限"
    echo "3. 网络连接是否正常"
    echo "4. 仓库URL是否正确"
    exit 1
fi
