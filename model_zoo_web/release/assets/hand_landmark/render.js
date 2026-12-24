// Run in Chromium with the original PNG and the native X5 JSON, in source pixels.
async ({ input, hands }) => {
  const image = new Image();
  image.src = input;
  await image.decode();
  if (image.naturalWidth !== 1672 || image.naturalHeight !== 941) throw Error('Unexpected input size');
  const canvas = document.createElement('canvas');
  canvas.width = image.naturalWidth;
  canvas.height = image.naturalHeight;
  const ctx = canvas.getContext('2d');
  ctx.drawImage(image, 0, 0);
  ctx.lineJoin = ctx.lineCap = 'round';
  const paths = [[0,1,2,3,4], [0,5,6,7,8], [5,9,10,11,12],
    [9,13,14,15,16], [13,17,18,19,20], [0,17]];
  if (hands.map(h => h.label).sort().join() !== 'Left,Right') throw Error('Expected two hands');
  for (const { label, landmarks } of hands) {
    if (landmarks.length !== 21) throw Error('Expected 21 landmarks');
    const accent = label === 'Left' ? '#00ffe1' : '#ffe654';
    const outline = '#15304b';
    for (const [width, color] of [[9, outline], [5, accent]]) {
      ctx.lineWidth = width;
      ctx.strokeStyle = color;
      for (const chain of paths) {
        ctx.beginPath();
        for (const i of chain) ctx.lineTo(landmarks[i][0], landmarks[i][1]);
        ctx.stroke();
      }
    }
    for (const [x, y] of landmarks) {
      ctx.beginPath();
      ctx.arc(x, y, 9, 0, Math.PI * 2);
      ctx.fillStyle = accent;
      ctx.fill();
      ctx.lineWidth = 3;
      ctx.strokeStyle = outline;
      ctx.stroke();
    }
  }
  return canvas.toDataURL('image/webp', 0.94);
}
