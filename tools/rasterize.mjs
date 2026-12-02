import sharp from 'sharp';
import fs from 'node:fs';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
const dir=path.resolve(path.dirname(fileURLToPath(import.meta.url)),'../assets');
for(const file of fs.readdirSync(dir).filter(f=>f.endsWith('.svg'))) await sharp(path.join(dir,file),{density:170}).png().toFile(path.join(dir,file.replace('.svg','.png')));
