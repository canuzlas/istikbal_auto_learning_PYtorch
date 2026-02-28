#!/bin/bash
# ═══════════════════════════════════════════════════════
# İstikbal AI — AWS'ye Dağıtım ve Eğitim Scripti
# ═══════════════════════════════════════════════════════
#
# Yerel makineden AWS EC2 GPU instance başlatıp eğitim yapar.
#
# Gereksinimler:
#   - AWS CLI yapılandırılmış olmalı (aws configure)
#   - Docker kurulu olmalı
#   - SSH key pair oluşturulmuş olmalı
#
# Kullanım:
#   ./scripts/deploy-aws.sh                     # Varsayılan ayarlar
#   ./scripts/deploy-aws.sh --instance p3.2xlarge --epochs 100
#

set -euo pipefail

# ─── Varsayılan değerler ─────────────────────────────
INSTANCE_TYPE="${INSTANCE_TYPE:-g4dn.xlarge}"
EPOCHS="${EPOCHS:-50}"
REGION="${AWS_REGION:-eu-central-1}"
KEY_NAME="${KEY_NAME:-istikbal-training}"
S3_BUCKET="${S3_BUCKET:-istikbal-ai-checkpoints}"
AMI_ID="${AMI_ID:-ami-0c55b159cbfafe1f0}"  # Amazon Linux 2 + GPU

# Argüman ayrıştırma
while [[ $# -gt 0 ]]; do
    case $1 in
        --instance) INSTANCE_TYPE="$2"; shift 2;;
        --epochs) EPOCHS="$2"; shift 2;;
        --region) REGION="$2"; shift 2;;
        --key) KEY_NAME="$2"; shift 2;;
        *) echo "Bilinmeyen argüman: $1"; exit 1;;
    esac
done

echo
echo "╔══════════════════════════════════════════════════╗"
echo "║    🚀 İstikbal AI — AWS Dağıtımı               ║"
echo "╚══════════════════════════════════════════════════╝"
echo
echo "   📋 Instance tipi : $INSTANCE_TYPE"
echo "   🔄 Epoch         : $EPOCHS"
echo "   🌍 Bölge         : $REGION"
echo "   🔑 Key pair      : $KEY_NAME"
echo

# ─── Adım 1: Docker image oluştur ───────────────────
echo "🏗️  Adım 1/4: Docker image oluşturuluyor..."
SCRIPT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$SCRIPT_DIR"

docker build -t istikbal-ai:latest .
echo "   ✅ Docker image hazır"

# ─── Adım 2: ECR'ye yükle ───────────────────────────
echo
echo "📤 Adım 2/4: ECR'ye yükleniyor..."

# ECR repo oluştur (yoksa)
aws ecr describe-repositories --repository-names istikbal-ai --region "$REGION" 2>/dev/null || \
    aws ecr create-repository --repository-name istikbal-ai --region "$REGION"

ECR_URI=$(aws ecr describe-repositories --repository-names istikbal-ai --region "$REGION" \
    --query 'repositories[0].repositoryUri' --output text)

# ECR login
aws ecr get-login-password --region "$REGION" | docker login --username AWS --password-stdin "$ECR_URI"

# Tag & push
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
docker tag istikbal-ai:latest "$ECR_URI:$TIMESTAMP"
docker tag istikbal-ai:latest "$ECR_URI:latest"
docker push "$ECR_URI:$TIMESTAMP"
docker push "$ECR_URI:latest"
echo "   ✅ Image ECR'ye yüklendi: $ECR_URI:$TIMESTAMP"

# ─── Adım 3: S3 bucket ──────────────────────────────
echo
echo "📦 Adım 3/4: S3 bucket kontrol..."
aws s3 mb "s3://$S3_BUCKET" --region "$REGION" 2>/dev/null || true
echo "   ✅ S3 bucket hazır: $S3_BUCKET"

# ─── Adım 4: EC2 instance başlat ────────────────────
echo
echo "🖥️  Adım 4/4: EC2 instance başlatılıyor..."

USER_DATA=$(cat <<EOF
#!/bin/bash
set -ex

# Docker başlat
systemctl start docker

# NVIDIA Container Toolkit
curl -fsSL https://nvidia.github.io/libnvidia-container/stable/rpm/nvidia-container-toolkit.repo | \
    tee /etc/yum.repos.d/nvidia-container-toolkit.repo
yum install -y nvidia-container-toolkit
nvidia-ctk runtime configure --runtime=docker
systemctl restart docker

# ECR login
aws ecr get-login-password --region $REGION | docker login --username AWS --password-stdin $ECR_URI

# Eğitimi başlat
mkdir -p /home/ec2-user/checkpoints
docker run --gpus all \
    -v /home/ec2-user/checkpoints:/app/checkpoints \
    -e EPOCHS=$EPOCHS \
    -e BATCH_SIZE=64 \
    $ECR_URI:$TIMESTAMP

# Checkpoint'ları S3'e yükle
aws s3 sync /home/ec2-user/checkpoints/ s3://$S3_BUCKET/$TIMESTAMP/

# Instance'ı kapat (maliyet kontrolü)
shutdown -h now
EOF
)

INSTANCE_ID=$(aws ec2 run-instances \
    --image-id "$AMI_ID" \
    --instance-type "$INSTANCE_TYPE" \
    --key-name "$KEY_NAME" \
    --region "$REGION" \
    --instance-initiated-shutdown-behavior terminate \
    --tag-specifications "ResourceType=instance,Tags=[{Key=Name,Value=istikbal-training-$TIMESTAMP},{Key=Project,Value=istikbal-ai}]" \
    --user-data "$USER_DATA" \
    --query 'Instances[0].InstanceId' --output text)

echo
echo "═══════════════════════════════════════════════════"
echo "  ✅ Eğitim instance başlatıldı!"
echo "  🖥️  Instance ID  : $INSTANCE_ID"
echo "  📋 Instance tipi : $INSTANCE_TYPE"
echo "  🔄 Epoch         : $EPOCHS"
echo "  📦 Checkpoint'lar: s3://$S3_BUCKET/$TIMESTAMP/"
echo
echo "  📊 Durumu izlemek için:"
echo "     aws ec2 describe-instances --instance-ids $INSTANCE_ID \\"
echo "       --query 'Reservations[0].Instances[0].State.Name'"
echo
echo "  🔌 SSH bağlantısı:"
PUBLIC_IP=$(aws ec2 describe-instances --instance-ids "$INSTANCE_ID" \
    --query 'Reservations[0].Instances[0].PublicIpAddress' --output text 2>/dev/null || echo "<bekliyor>")
echo "     ssh -i ${KEY_NAME}.pem ec2-user@$PUBLIC_IP"
echo
echo "  ⚠️  Instance eğitim bitince otomatik kapanacak"
echo "═══════════════════════════════════════════════════"
echo
