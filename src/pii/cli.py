import argparse
import json
import sys
from pathlib import Path
from .anonymizer import AnonymizationSession,mask
from .detector import HybridDetector


def main():
    parser=argparse.ArgumentParser(description="Распознавание и синонимическое обезличивание ПДн, вариант 12")
    parser.add_argument("command",choices=["recognize","anonymize","mask"])
    parser.add_argument("--text",help="Исходный текст")
    parser.add_argument("--input",type=Path,help="Текстовый UTF-8 файл")
    parser.add_argument("--output",type=Path,help="Сохранить JSON")
    parser.add_argument("--model",default=Path(__file__).resolve().parents[2]/"models/person")
    parser.add_argument("--device",choices=["cpu","cuda"])
    args=parser.parse_args()
    if (args.text is None)==(args.input is None):parser.error("Specify one of --text or --input")
    text=args.text if args.text is not None else args.input.read_text(encoding="utf-8")
    detector=HybridDetector(args.model,args.device);spans=detector(text)
    result={"entities":[s.triple() for s in spans]}
    if args.command=="anonymize":result["anonymized_text"],_=AnonymizationSession().anonymize(text,spans)
    elif args.command=="mask":result["anonymized_text"]=mask(text,spans)
    payload=json.dumps(result,ensure_ascii=False,indent=2)
    if args.output:args.output.write_text(payload,encoding="utf-8")
    else:print(payload)


if __name__=="__main__":main()
