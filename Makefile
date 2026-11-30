# OmniEdge 常用命令
.PHONY: help convert tiny selftest test assets cpp-test android clean

help:
	@echo "make tiny       - 生成迷你模型并转换+校验（无需联网）"
	@echo "make selftest   - 跑训练调度器自检"
	@echo "make test       - 全量自检（tests/run_all.py）"
	@echo "make assets     - 重新生成 docs/assets 的图"
	@echo "make cpp-test   - 编译并运行 core_engine 单元测试"
	@echo "make convert    - 转换 Qwen2.5-0.5B（需要联网/HF）"
	@echo "make android    - 构建 debug APK"

tiny:
	python converter/tests/make_tiny_model.py
	python converter/convert.py --model converter/tests/tiny_qwen --out models/tiny.omniex --backend reference
	python converter/verify_omniex.py models/tiny.omniex --check-sha

selftest:
	python desktop_train/loss_scheduler.py
	python desktop_train/train_omni.py --selftest --out-dir ./runs/selftest

test:
	python tests/run_all.py

assets:
	python tools/make_assets.py

cpp-test:
	cmake -B build -DCMAKE_BUILD_TYPE=Release -DOMNI_BUILD_TESTS=ON core_engine
	cmake --build build -j
	./build/test_ops

convert:
	python converter/convert.py --model Qwen/Qwen2.5-0.5B-Instruct \
		--out models/qwen2.5-0.5b-int4.omniex --backend auto

android:
	cd android_app && ./gradlew :app:assembleDebug

clean:
	rm -rf build models/*.omniex models/*.part
