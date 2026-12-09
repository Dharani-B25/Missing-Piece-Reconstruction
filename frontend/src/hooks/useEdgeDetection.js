import { useCallback, useEffect, useState } from 'react';
import { damageApi } from '../services/api';
import { useWorkspace } from '../context/WorkspaceContext';

export function useEdgeDetection() {
  const { activeImage, setActiveImage } = useWorkspace();
  const [uploadedImages, setUploadedImages] = useState([]);
  const [edgeResult, setEdgeResult] = useState(null);
  const [edgeHistory, setEdgeHistory] = useState([]);
  const [loading, setLoading] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [error, setError] = useState(null);

  const refreshUploadedImages = useCallback(async () => {
    try {
      const list = await damageApi.listUploadedImages();
      setUploadedImages(list);
      if (!activeImage && list.length > 0) {
        setActiveImage(list[0]);
      }
    } catch (err) {
      setError(err.message);
    }
  }, [activeImage, setActiveImage]);

  useEffect(() => {
    refreshUploadedImages();
  }, [refreshUploadedImages]);

  useEffect(() => {
    if (!activeImage) {
      setEdgeResult(null);
      setEdgeHistory([]);
      return;
    }
    let cancelled = false;
    (async () => {
      try {
        const hist = await damageApi.listEdgeDetections(activeImage.image_id);
        if (!cancelled) setEdgeHistory(hist);
      } catch {
        // non-blocking history fetch
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [activeImage?.image_id]);

  const uploadForEdgeDetection = useCallback(
    async (file) => {
      setUploading(true);
      setError(null);
      try {
        const uploaded = await damageApi.uploadImage(file);
        setActiveImage(uploaded);
        setEdgeResult(null);
        await refreshUploadedImages();
        return uploaded;
      } catch (err) {
        setError(err.message);
        return null;
      } finally {
        setUploading(false);
      }
    },
    [refreshUploadedImages, setActiveImage]
  );

  const runEdgeDetection = useCallback(
    async ({ minThreshold = 50, maxThreshold = 150, blurKernelSize = 5 } = {}) => {
      if (!activeImage) {
        setError('Upload or select an image before running Edge Detection.');
        return null;
      }
      if (minThreshold >= maxThreshold) {
        setError('Minimum threshold must be strictly less than maximum threshold.');
        return null;
      }
      setLoading(true);
      setError(null);
      try {
        const result = await damageApi.detectEdges({
          imageId: activeImage.image_id,
          minThreshold,
          maxThreshold,
          blurKernelSize,
        });
        setEdgeResult(result);
        const hist = await damageApi.listEdgeDetections(activeImage.image_id);
        setEdgeHistory(hist);
        return result;
      } catch (err) {
        setError(err.message);
        return null;
      } finally {
        setLoading(false);
      }
    },
    [activeImage]
  );

  return {
    activeImage,
    setActiveImage,
    uploadedImages,
    edgeResult,
    edgeHistory,
    loading,
    uploading,
    error,
    setError,
    uploadForEdgeDetection,
    runEdgeDetection,
    refreshUploadedImages,
  };
}
