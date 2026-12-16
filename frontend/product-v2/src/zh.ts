import messages from './terms.json';

const text: Record<string,string> = messages;

// Translate controlled API strings only. User notes, requests, IDs and payloads stay unchanged.
export function zh(value: string) {
  if (Object.hasOwn(text, value)) return text[value];
  return value
    .replace(/^(\d+) model-flagged categories in this (\d+)-category review scope\./, '本次共查看 $2 个类别，模型原始结果标记了 $1 项。')
    .replace(/ (\d+) categories need another look; raw flags have not changed\./, '其中 $1 项待确认，模型原始标记保持不变。')
    .split(/(?<=\.) +/).map(part=> Object.hasOwn(text,part) ? text[part] : part).join('');
}

export const practiceName = (name: string) =>
  zh(name).replace(/^Practice (\d+)(\.mp4)$/i, '练习 $1$2');

export function localLabels(labels: Record<string,string>){
  return Object.fromEntries(Object.entries(labels).map(([key,label])=>[key,zh(label)]));
}

export function moduleName(id:string, status?:string, implementation?:string){
  if(status) return zh(status);
  if(!implementation) return '未连接';
  const titles:Record<string,string>={M1:'骨架识别',M2:'多源结果融合',M3:'置信度校准与复核',M4:'任务调度',M5:'RGB 视觉识别'};
  return (titles[id]||id)+' · '+implementation;
}

