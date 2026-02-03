import os
import time
import json
import urllib.request
import torch
import torch.nn as nn
import torchvision.models as models
import wandb

# --- 슬랙 전송 함수 ---
def send_slack(msg):
    webhook_url = os.environ.get("SLACK_WEBHOOK_URL")
    if not webhook_url: return
    
    payload = {"text": msg}
    req = urllib.request.Request(
        webhook_url, 
        data=json.dumps(payload).encode("utf-8"), 
        headers={"Content-Type": "application/json"}
    )
    try:
        urllib.request.urlopen(req)
    except Exception as e:
        print(f"❌ Slack 전송 실패: {e}")

# --- 메인 학습 로직 ---
if __name__ == "__main__":
    # 1. 설정
    EPOCHS = 5
    BATCH_SIZE = 16
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    print(f"⚙️ Device: {DEVICE}")

    # 2. WandB 초기화 (ResNeXt 프로젝트)
    run = wandb.init(project="lcft-research", name="resnext-test-run")
    
    # [핵심] WandB URL 가져오기
    run_url = run.get_url()
    
    # 3. 시작 알림 (URL 포함)
    start_msg = (
        f"🚀 [Start] ResNeXt-101 학습 시작!\n"
        f"🖥️ Device: {DEVICE}\n"
        f"📊 WandB: {run_url}"
    )
    send_slack(start_msg)
    print(start_msg)

    # 4. 모델 로드 (ResNeXt-101)
    print("📦 Loading ResNeXt-101 model...")
    try:
        model = models.resnext101_32x8d(weights=None) # 테스트니까 가중치 없이 (속도 위해)
        model.to(DEVICE)
        model.train()
        print("✅ Model loaded successfully.")
    except Exception as e:
        send_slack(f"❌ [Error] 모델 로드 실패: {e}")
        raise e

    # 5. 가상 학습 루프 (데이터셋 없이 텐서만 돌려서 파이프라인 테스트)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(EPOCHS):
        # 가상 데이터 (Batch, Channel, Height, Width)
        inputs = torch.randn(BATCH_SIZE, 3, 224, 224).to(DEVICE)
        targets = torch.randint(0, 1000, (BATCH_SIZE,)).to(DEVICE)

        # Forward
        outputs = model(inputs)
        loss = criterion(outputs, targets)

        # Backward
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # 로그 기록
        current_loss = loss.item()
        wandb.log({"loss": current_loss, "epoch": epoch})
        
        log_msg = f"🔄 [Epoch {epoch+1}/{EPOCHS}] Loss: {current_loss:.4f}"
        print(log_msg)
        
        # 매 Epoch마다 슬랙 알림 (너무 자주 오면 귀찮으니 2 epoch 마다 보내기 예시)
        if (epoch + 1) % 2 == 0:
            send_slack(log_msg)
        
        time.sleep(1)

    # 6. 종료 알림
    finish_msg = "✅ [Finish] ResNeXt-101 학습이 정상적으로 완료되었습니다."
    send_slack(finish_msg)
    wandb.finish()