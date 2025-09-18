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

# 注册vLLM模型
try:
    from vllm import ModelRegistry
    from cosyvoice.vllm.cosyvoice2 import CosyVoice2ForCausalLM
    ModelRegistry.register_model("CosyVoice2ForCausalLM", CosyVoice2ForCausalLM)
    print("✅ 成功注册vLLM模型: CosyVoice2ForCausalLM")
except ImportError as e:
    print(f"⚠️  vLLM模型注册失败: {e}")
except Exception as e:
    print(f"⚠️  模型注册异常: {e}")

from cosyvoice.cli.cosyvoice import CosyVoice, CosyVoice2
from cosyvoice.utils.file_utils import load_wav

app = FastAPI()
# set cross region allowance
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"])


def generate_data(model_output):
    for i in model_output:
        tts_audio = (i['tts_speech'].numpy() * (2 ** 15)).astype(np.int16).tobytes()
        yield tts_audio


@app.get("/inference_sft")
@app.post("/inference_sft")
async def inference_sft(tts_text: str = Form(), spk_id: str = Form(), stream: bool = Form(False), speed: float = Form(1.0)):
    model_output = cosyvoice.inference_sft(tts_text, spk_id, stream=stream, speed=speed)
    return StreamingResponse(generate_data(model_output))


@app.get("/inference_zero_shot")
@app.post("/inference_zero_shot")
async def inference_zero_shot(tts_text: str = Form(), prompt_text: str = Form(), prompt_wav: UploadFile = File(), stream: bool = Form(False), speed: float = Form(1.0)):
    prompt_speech_16k = load_wav(prompt_wav.file, 16000)
    model_output = cosyvoice.inference_zero_shot(tts_text, prompt_text, prompt_speech_16k, stream=stream, speed=speed)
    return StreamingResponse(generate_data(model_output))


@app.get("/inference_cross_lingual")
@app.post("/inference_cross_lingual")
async def inference_cross_lingual(tts_text: str = Form(), prompt_wav: UploadFile = File(), stream: bool = Form(False), speed: float = Form(1.0)):
    prompt_speech_16k = load_wav(prompt_wav.file, 16000)
    model_output = cosyvoice.inference_cross_lingual(tts_text, prompt_speech_16k, stream=stream, speed=speed)
    return StreamingResponse(generate_data(model_output))


@app.get("/inference_instruct")
@app.post("/inference_instruct")
async def inference_instruct(tts_text: str = Form(), spk_id: str = Form(), instruct_text: str = Form(), stream: bool = Form(False), speed: float = Form(1.0)):
    model_output = cosyvoice.inference_instruct(tts_text, spk_id, instruct_text, stream=stream, speed=speed)
    return StreamingResponse(generate_data(model_output))


@app.get("/inference_instruct2")
@app.post("/inference_instruct2")
async def inference_instruct2(tts_text: str = Form(), instruct_text: str = Form(), prompt_wav: UploadFile = File(), stream: bool = Form(False), speed: float = Form(1.0)):
    prompt_speech_16k = load_wav(prompt_wav.file, 16000)
    model_output = cosyvoice.inference_instruct2(tts_text, instruct_text, prompt_speech_16k, stream=stream, speed=speed)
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
                        help='enable JIT compilation for acceleration')
    parser.add_argument('--load_trt',
                        action='store_true', 
                        help='enable TensorRT for acceleration')
    parser.add_argument('--load_vllm',
                        action='store_true',
                        help='enable vLLM for LLM acceleration')
    parser.add_argument('--fp16',
                        action='store_true',
                        help='enable FP16 for memory optimization')
    args = parser.parse_args()
    
    print(f"🚀 启动CosyVoice服务器...")
    print(f"📁 模型目录: {args.model_dir}")
    print(f"⚡ JIT加速: {'✅' if args.load_jit else '❌'}")
    print(f"🔥 TensorRT: {'✅' if args.load_trt else '❌'}")
    print(f"🧠 vLLM加速: {'✅' if args.load_vllm else '❌'}")
    print(f"💾 FP16优化: {'✅' if args.fp16 else '❌'}")
    
    try:
        cosyvoice = CosyVoice(args.model_dir)
        print(f"✅ 成功加载CosyVoice 1.0模型")
    except Exception:
        try:
            cosyvoice = CosyVoice2(args.model_dir, 
                                   load_jit=args.load_jit,
                                   load_trt=args.load_trt, 
                                   load_vllm=args.load_vllm,
                                   fp16=args.fp16)
            print(f"✅ 成功加载CosyVoice 2.0模型")
        except Exception as e:
            print(f"❌ 模型加载失败: {e}")
            raise TypeError('no valid model_type!')
    
    print(f"🌐 服务器启动于端口: {args.port}")
    uvicorn.run(app, host="0.0.0.0", port=args.port)
