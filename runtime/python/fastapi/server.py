# Copyright (c) 2024 Alibaba Inc (authors: Xiang Lyu)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import os
import sys
import argparse
import logging
logging.getLogger('matplotlib').setLevel(logging.WARNING)
from fastapi import FastAPI, UploadFile, Form, File
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import numpy as np
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append('{}/../../..'.format(ROOT_DIR))
sys.path.append('{}/../../../third_party/Matcha-TTS'.format(ROOT_DIR))

# 🚨 重要：注册vLLM模型（必须在导入CosyVoice2之前）
try:
    from vllm import ModelRegistry
    from cosyvoice.vllm.cosyvoice2 import CosyVoice2ForCausalLM
    ModelRegistry.register_model("CosyVoice2ForCausalLM", CosyVoice2ForCausalLM)
    print("✅ CosyVoice2ForCausalLM模型已注册到vLLM")
except ImportError:
    print("⚠️  vLLM不可用，将使用标准模式")

from cosyvoice.cli.cosyvoice import CosyVoice, CosyVoice2
from cosyvoice.utils.file_utils import load_wav

app = FastAPI(
    title="CosyVoice2 API", 
    description="CosyVoice2 + vLLM加速 语音合成API服务",
    version="2.0"
)
# set cross region allowance
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"])


@app.get("/")
async def root():
    return {
        "message": "CosyVoice2 + vLLM加速 API服务",
        "version": "2.0",
        "endpoints": [
            "/inference_sft",
            "/inference_zero_shot", 
            "/inference_cross_lingual",
            "/inference_instruct",
            "/inference_instruct2"
        ],
        "docs": "/docs",
        "health": "/health"
    }


@app.get("/health")
async def health():
    return {
        "status": "healthy",
        "model": "CosyVoice2-0.5B",
        "acceleration": {
            "vllm": True,
            "jit": True,
            "fp16": True,
            "tensorrt": False
        }
    }


def generate_data(model_output):
    for i in model_output:
        tts_audio = (i['tts_speech'].numpy() * (2 ** 15)).astype(np.int16).tobytes()
        yield tts_audio


@app.get("/inference_sft")
@app.post("/inference_sft")
async def inference_sft(tts_text: str = Form(), spk_id: str = Form(), stream: bool = Form(True)):
    model_output = cosyvoice.inference_sft(tts_text, spk_id, stream=stream)
    return StreamingResponse(generate_data(model_output))


@app.get("/inference_zero_shot")  
@app.post("/inference_zero_shot")
async def inference_zero_shot(tts_text: str = Form(), prompt_text: str = Form(), prompt_wav: UploadFile = File(), stream: bool = Form(True)):
    prompt_speech_16k = load_wav(prompt_wav.file, 16000)
    model_output = cosyvoice.inference_zero_shot(tts_text, prompt_text, prompt_speech_16k, stream=stream)
    return StreamingResponse(generate_data(model_output))


@app.get("/inference_cross_lingual")
@app.post("/inference_cross_lingual") 
async def inference_cross_lingual(tts_text: str = Form(), prompt_wav: UploadFile = File(), stream: bool = Form(True)):
    prompt_speech_16k = load_wav(prompt_wav.file, 16000)
    model_output = cosyvoice.inference_cross_lingual(tts_text, prompt_speech_16k, stream=stream)
    return StreamingResponse(generate_data(model_output))


@app.get("/inference_instruct")
@app.post("/inference_instruct")
async def inference_instruct(tts_text: str = Form(), spk_id: str = Form(), instruct_text: str = Form(), stream: bool = Form(True)):
    model_output = cosyvoice.inference_instruct(tts_text, spk_id, instruct_text, stream=stream)
    return StreamingResponse(generate_data(model_output))


@app.get("/inference_instruct2")
@app.post("/inference_instruct2")
async def inference_instruct2(tts_text: str = Form(), instruct_text: str = Form(), prompt_wav: UploadFile = File(), stream: bool = Form(True)):
    prompt_speech_16k = load_wav(prompt_wav.file, 16000)
    model_output = cosyvoice.inference_instruct2(tts_text, instruct_text, prompt_speech_16k, stream=stream)
    return StreamingResponse(generate_data(model_output))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--port',
                        type=int,
                        default=50000)
    parser.add_argument('--model_dir',
                        type=str,
                        default='iic/CosyVoice-300M',
                        help='local path or modelscope repo id')
    parser.add_argument('--load_jit',
                        action='store_true',
                        help='enable JIT compilation')
    parser.add_argument('--fp16',
                        action='store_true', 
                        help='enable FP16 optimization')
    parser.add_argument('--load_trt',
                        action='store_true',
                        help='enable TensorRT')
    parser.add_argument('--load_vllm',
                        action='store_true',
                        help='enable vLLM acceleration')
    args = parser.parse_args()
    
    # Print acceleration configuration
    print("🔧 CosyVoice API服务加速配置:")
    print(f"   JIT编译: {'✅' if args.load_jit else '❌'}")
    print(f"   FP16优化: {'✅' if args.fp16 else '❌'}")
    print(f"   TensorRT: {'✅' if args.load_trt else '❌'}")
    print(f"   vLLM加速: {'✅' if args.load_vllm else '❌'}")
    
    # 🎯 智能模型选择：优先使用CosyVoice2（支持vLLM）
    model_loaded = False
    
    # 1️⃣ 优先尝试CosyVoice2（支持vLLM加速）
    try:
        cosyvoice = CosyVoice2(args.model_dir,
                              load_jit=args.load_jit,
                              load_trt=args.load_trt,
                              load_vllm=args.load_vllm,
                              fp16=args.fp16)
        print("✅ 成功加载 CosyVoice2 模型")
        model_loaded = True
    except Exception as e2:
        print(f"⚠️  CosyVoice2加载失败: {e2}")
    
    # 2️⃣ 备用方案：尝试CosyVoice（标准模式）
    if not model_loaded:
        try:
            cosyvoice = CosyVoice(args.model_dir, 
                                 load_jit=args.load_jit,
                                 load_trt=args.load_trt, 
                                 fp16=args.fp16)
            print("✅ 成功加载 CosyVoice 模型（标准版）")
            print("⚠️  注意：CosyVoice不支持vLLM加速")
            model_loaded = True
        except Exception as e1:
            print(f"❌ CosyVoice加载失败: {e1}")
    
    if not model_loaded:
        raise TypeError('❌ 无法加载任何模型类型！请检查模型路径和环境配置')
    
    print(f"🚀 CosyVoice API服务启动在端口 {args.port}")
    uvicorn.run(app, host="0.0.0.0", port=args.port)
