import sys, os

with open('generate_phase1_experiments_full.py', encoding='utf-8') as f:
    content = f.read()

extra = {
    0x2248: '~',   # almost equal
    0x2212: '-',   # minus sign
    0x03BB: 'lambda',  # lambda symbol
    0x0394: 'Delta',   # Greek capital delta
}
for cp, repl in extra.items():
    content = content.replace(chr(cp), repl)

# final catch-all
cleaned = ''.join(c if ord(c) <= 255 else '?' for c in content)
remaining = [ord(c) for c in content if ord(c) > 255]

with open('generate_phase1_experiments_full.py', 'w', encoding='utf-8') as f:
    f.write(cleaned)

print('Remaining non-latin1:', remaining)
print('Done.')
