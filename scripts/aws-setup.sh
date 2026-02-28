#!/bin/bash
# ═══════════════════════════════════════════════════════
# İstikbal AI — AWS EC2 GPU Instance Kurulum Scripti
# ═══════════════════════════════════════════════════════
#
# Bu script AWS EC2 GPU instance üzerinde çalıştırılır.
# g4dn.xlarge (T4) veya p3.2xlarge (V100) önerilir.
#
# Kullanım:
#   ssh -i key.pem ec2-user@<IP> 'bash -s' < scripts/aws-setup.sh
#

set -euo pipefail

echo "╔══════════════════════════════════════════════════╗"
echo "║    🧠 İstikbal AI — AWS GPU Ortam Kurulumu      ║"
echo "╚══════════════════════════════════════════════════╝"
echo

# ─── Sistem güncelleme ───────────────────────────────
echo "📦 Sistem güncelleniyor..."
sudo yum update -y

# ─── Docker kurulumu ─────────────────────────────────
echo "🐳 Docker kuruliyor..."
sudo yum install -y docker git
sudo systemctl start docker
sudo systemctl enable docker
sudo usermod -aG docker ec2-user

# ─── NVIDIA Container Toolkit ────────────────────────
echo "🎮 NVIDIA Container Toolkit kuruluyor..."
distribution=$(. /etc/os-release;echo $ID$VERSION_ID)
curl -fsSL https://nvidia.github.io/libnvidia-container/stable/rpm/nvidia-container-toolkit.repo | \
    sudo tee /etc/yum.repos.d/nvidia-container-toolkit.repo
sudo yum install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker

# ─── GPU doğrulama ───────────────────────────────────
echo "🔍 GPU kontrolü..."
nvidia-smi || echo "⚠️  nvidia-smi bulunamadı, AMI'nin GPU sürücülerini içerdiğinden emin olun"

# ─── AWS CLI yapılandırma ────────────────────────────
echo "☁️  AWS CLI yapılandırılıyor..."
aws configure set default.region eu-central-1

# ─── Proje dizini ────────────────────────────────────
echo "📁 Proje dizini oluşturuluyor..."
mkdir -p ~/istikbal-ai
cd ~/istikbal-ai

echo
echo "═══════════════════════════════════════════════════"
echo "  ✅ Ortam kurulumu tamamlandı!"
echo "  📋 Sonraki adımlar:"
echo "     1. GitHub repo'yu klonlayın:"
echo "        git clone <GITHUB_REPO_URL> ."
echo "     2. Docker image oluşturun:"
echo "        docker build -t istikbal-ai ."
echo "     3. Eğitimi başlatın:"
echo "        docker run --gpus all \\"
echo "          -v \$(pwd)/core-model/checkpoints:/app/checkpoints \\"
echo "          -e EPOCHS=50 \\"
echo "          istikbal-ai"
echo "═══════════════════════════════════════════════════"
echo
