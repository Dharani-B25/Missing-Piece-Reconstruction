/**
 * Convert a binary white-on-black PNG data URL (from the backend) into a
 * transparent-background red-tinted PNG data URL suitable for Fabric.js overlay.
 */
export function binaryMaskToRedOverlayDataUrl(binaryDataUrl) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload = () => {
      const canvas = document.createElement('canvas');
      canvas.width = img.width;
      canvas.height = img.height;
      const ctx = canvas.getContext('2d');
      ctx.drawImage(img, 0, 0);
      const imageData = ctx.getImageData(0, 0, canvas.width, canvas.height);
      const data = imageData.data;
      for (let i = 0; i < data.length; i += 4) {
        const lum = data[i]; // grayscale mask R=G=B
        if (lum > 127) {
          data[i] = 239;     // R
          data[i + 1] = 68;  // G
          data[i + 2] = 68;  // B
          data[i + 3] = 220; // Alpha (canvas wrapper controls user opacity)
        } else {
          data[i + 3] = 0;   // Transparent intact pixel
        }
      }
      ctx.putImageData(imageData, 0, 0);
      resolve(canvas.toDataURL('image/png'));
    };
    img.onerror = (err) => reject(err);
    img.src = binaryDataUrl;
  });
}

/**
 * Export a Fabric.js canvas (which holds only mask objects over a transparent
 * background) into a strict binary white-on-black PNG at the original image's
 * native pixel dimensions.
 */
export function fabricCanvasToBinaryMaskDataUrl(fabricCanvas, nativeWidth, nativeHeight) {
  if (!fabricCanvas) return null;

  // Deselect active selection box so selection handles are not rasterized into the mask
  const active = fabricCanvas.getActiveObject();
  if (active) {
    fabricCanvas.discardActiveObject();
    fabricCanvas.renderAll();
  }

  const displayW = fabricCanvas.getWidth();
  const multiplier = displayW > 0 ? nativeWidth / displayW : 1;
  const rgbaDataUrl = fabricCanvas.toDataURL({
    format: 'png',
    multiplier,
  });

  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => {
      const out = document.createElement('canvas');
      out.width = nativeWidth;
      out.height = nativeHeight;
      const ctx = out.getContext('2d');
      ctx.drawImage(img, 0, 0, nativeWidth, nativeHeight);
      const imgData = ctx.getImageData(0, 0, nativeWidth, nativeHeight);
      const px = imgData.data;
      let damagedCount = 0;

      for (let i = 0; i < px.length; i += 4) {
        const isDamaged = px[i + 3] > 20;
        const val = isDamaged ? 255 : 0;
        if (isDamaged) damagedCount += 1;
        px[i] = val;
        px[i + 1] = val;
        px[i + 2] = val;
        px[i + 3] = 255;
      }
      ctx.putImageData(imgData, 0, 0);
      resolve({
        dataUrl: out.toDataURL('image/png'),
        damagedPixels: damagedCount,
      });
    };
    img.onerror = (err) => reject(err);
    img.src = rgbaDataUrl;
  });
}
