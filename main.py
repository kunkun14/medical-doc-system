import subprocess
import sys


def run_streamlit() -> None:
    subprocess.run([sys.executable, "-m", "streamlit", "run", "ui/app.py"])


def run_api() -> None:
    subprocess.run(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "ui.api:app",
            "--reload",
            "--host",
            "0.0.0.0",
            "--port",
            "8000",
        ]
    )


if __name__ == "__main__":
    print("医疗文书生成系统")
    print("1. 启动 Streamlit WebUI")
    print("2. 启动 FastAPI 服务")
    choice = input("请选择 (1/2): ").strip()

    if choice == "1":
        run_streamlit()
    elif choice == "2":
        run_api()
    else:
        print("无效选择")
