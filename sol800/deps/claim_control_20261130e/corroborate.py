"""Local, frozen RGB second opinion on a weak source and the current view."""
import json
import os
from pathlib import Path
import select
import subprocess
import sys
import tempfile

from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MODEL_PATH = ROOT / "models/pinverify/Qwen3-VL-4B-Instruct"
OPTIONS = {"VISIBLE", "ABSENT", "UNCERTAIN"}


def inspect(model, processor, source, box, current, label):
    import torch
    src = source.convert("RGB").resize((518,518))
    crop = src.crop(tuple(box))
    framed = src.copy()
    ImageDraw.Draw(framed).rectangle(tuple(box), outline=(255,170,10), width=2)
    checks = [
        ([framed,crop],f"Is a {label} visibly inside the orange rectangle? The second image is the crop. Ignore objects outside the rectangle."),
        ([current.convert("RGB").resize((518,518))],f"Is a {label} visible anywhere in this observation?"),
    ]
    out = []
    for images, question in checks:
        prompt = question + " Reply with exactly one word: VISIBLE if identifiable, ABSENT if clearly absent, UNCERTAIN if ambiguous or obscured."
        messages = [dict(role="user",content=[dict(type="image",image=im) for im in images]+[dict(type="text",text=prompt)])]
        batch = processor.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,
                                              return_dict=True,return_tensors="pt").to(model.device)
        with torch.inference_mode():
            seq = model.generate(**batch,max_new_tokens=6,do_sample=False)
        answer = processor.batch_decode(seq[:,batch.input_ids.shape[1]:],skip_special_tokens=True)[0].strip().upper()
        out.append(answer if answer in OPTIONS else "UNCERTAIN")
    return out


def serve():
    import torch
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    processor = AutoProcessor.from_pretrained(MODEL_PATH,use_fast=False,local_files_only=True)
    model = Qwen3VLForConditionalGeneration.from_pretrained(MODEL_PATH,dtype=torch.bfloat16,
                device_map="cuda:0",attn_implementation="sdpa",local_files_only=True).eval()
    print("READY",flush=True)
    for line in sys.stdin:
        job = json.loads(line)
        with Image.open(job["source"]) as source, Image.open(job["current"]) as current:
            out = inspect(model,processor,source,job["box"],current,job["label"])
        print(json.dumps(out),flush=True)


class Corroborator:
    def __init__(self):
        self.proc = None
        self.disabled = False

    def read(self):
        if not select.select([self.proc.stdout],[],[],90)[0]:
            raise TimeoutError("local visual verifier timed out")
        line = self.proc.stdout.readline()
        if not line:
            raise EOFError("local verifier exited")
        return line.strip()

    def assess(self, source, box, current, label):
        if self.disabled:
            return ["UNAVAILABLE","UNAVAILABLE"]
        try:
            if self.proc is None:
                env = {**os.environ,"HF_HUB_OFFLINE":"1","TRANSFORMERS_OFFLINE":"1"}
                for key in ("PYTHONPATH","PYTHONHOME","LD_LIBRARY_PATH"):
                    env.pop(key,None)
                self.proc = subprocess.Popen([str(ROOT/"b_verification/env/bin/python"),"-Bu",str(Path(__file__).resolve()),"serve"],
                    stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,env=env)
                if self.read()!="READY":
                    raise ValueError("local verifier failed startup")
            with tempfile.TemporaryDirectory() as tmp:
                src = Path(tmp)/"src.png"
                cur = Path(tmp)/"current.png"
                source.save(src)
                current.save(cur)
                self.proc.stdin.write(json.dumps(dict(source=str(src),current=str(cur),box=box,label=label))+"\n")
                self.proc.stdin.flush()
                result=json.loads(self.read())
                if len(result)!=2 or any(value not in OPTIONS for value in result):
                    raise ValueError("unexpected verifier reply")
                return result
        except (OSError,EOFError,TimeoutError,ValueError):
            self.disabled=True
            self.close()
            return ["UNAVAILABLE","UNAVAILABLE"]

    def close(self):
        if self.proc is not None:
            self.proc.stdin.close()
            if self.proc.poll() is None:
                self.proc.terminate()
            self.proc.wait()
            self.proc=None


if __name__=="__main__":
    serve()
