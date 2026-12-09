import { useCallback, useEffect, useState } from 'react';
import { damageApi } from '../services/api';
import { useWorkspace } from '../context/WorkspaceContext';

export function useDamagePipeline() {
  const {
    activeImage,
    setActiveImage,
    detectionResult,
    setDetectionResult,
    severityReport,
    setSeverityReport,
    savedMasks,
    setSavedMasks,
    statusMessage,
    setStatusMessage,
    errorMessage,
    setErrorMessage,
  } = useWorkspace();

  const [samples, setSamples] = useState([]);
  const [pipelineStatus, setPipelineStatus] = useState(null);
  const [loading, setLoading] = useState({
    upload: false,
    detect: false,
    severity: false,
    save: false,
  });

  const refreshSamplesAndStatus = useCallback(async () => {
    try {
      const [healthData, sampleList] = await Promise.all([
        damageApi.health(),
        damageApi.listSamples(),
      ]);
      setPipelineStatus(healthData.pipeline);
      setSamples(sampleList);
    } catch (err) {
      setErrorMessage(err.message);
    }
  }, [setErrorMessage]);

  useEffect(() => {
    refreshSamplesAndStatus();
  }, [refreshSamplesAndStatus]);

  const uploadImage = useCallback(
    async (file) => {
      setLoading((s) => ({ ...s, upload: true }));
      setErrorMessage(null);
      try {
        const uploaded = await damageApi.uploadImage(file);
        setActiveImage(uploaded);
        setDetectionResult(null);
        setSeverityReport(null);
        setSavedMasks([]);
        setStatusMessage(`Uploaded "${uploaded.original_name}" (${uploaded.width}×${uploaded.height}px).`);
        return uploaded;
      } catch (err) {
        setErrorMessage(err.message);
        return null;
      } finally {
        setLoading((s) => ({ ...s, upload: false }));
      }
    },
    [setActiveImage, setDetectionResult, setErrorMessage, setSavedMasks, setSeverityReport, setStatusMessage]
  );

  const loadSample = useCallback(
    async (sampleName) => {
      setLoading((s) => ({ ...s, upload: true }));
      setErrorMessage(null);
      try {
        const loaded = await damageApi.loadSample(sampleName);
        setActiveImage(loaded);
        setDetectionResult(null);
        setSeverityReport(null);
        setSavedMasks([]);
        setStatusMessage(`Loaded sample "${loaded.original_name}" (${loaded.width}×${loaded.height}px).`);
        return loaded;
      } catch (err) {
        setErrorMessage(err.message);
        return null;
      } finally {
        setLoading((s) => ({ ...s, upload: false }));
      }
    },
    [setActiveImage, setDetectionResult, setErrorMessage, setSavedMasks, setSeverityReport, setStatusMessage]
  );

  const runDetection = useCallback(
    async ({ sensitivity = 0.55, mode = 'auto', includeTypes = null, dilationPx = 2 } = {}) => {
      if (!activeImage) return null;
      setLoading((s) => ({ ...s, detect: true }));
      setErrorMessage(null);
      try {
        const result = await damageApi.detectDamage({
          imageId: activeImage.image_id,
          sensitivity,
          mode,
          includeTypes,
          dilationPx,
        });
        setDetectionResult(result);
        setSeverityReport(result.severity);
        setStatusMessage(
          `Detected ${result.regions.length} damaged region(s) (${result.severity.severity_label}) in ${result.processing_ms} ms.`
        );
        return result;
      } catch (err) {
        setErrorMessage(err.message);
        return null;
      } finally {
        setLoading((s) => ({ ...s, detect: false }));
      }
    },
    [activeImage, setDetectionResult, setErrorMessage, setSeverityReport, setStatusMessage]
  );

  const reclassifySeverity = useCallback(
    async (maskBase64) => {
      if (!activeImage || !maskBase64) return null;
      setLoading((s) => ({ ...s, severity: true }));
      try {
        const report = await damageApi.classifySeverity({
          imageId: activeImage.image_id,
          maskBase64,
          detectionId: detectionResult?.detection_id || null,
        });
        setSeverityReport(report);
        return report;
      } catch (err) {
        setErrorMessage(err.message);
        return null;
      } finally {
        setLoading((s) => ({ ...s, severity: false }));
      }
    },
    [activeImage, detectionResult, setErrorMessage, setSeverityReport]
  );

  const saveFinalMask = useCallback(
    async ({ maskBase64, sourceMode = 'hybrid', notes = '' }) => {
      if (!activeImage || !maskBase64) return null;
      setLoading((s) => ({ ...s, save: true }));
      setErrorMessage(null);
      try {
        const saved = await damageApi.saveMask({
          imageId: activeImage.image_id,
          maskBase64,
          sourceMode,
          detectionId: detectionResult?.detection_id || null,
          notes,
        });
        setSeverityReport(saved.severity);
        const list = await damageApi.listSavedMasks(activeImage.image_id);
        setSavedMasks(list);
        setStatusMessage(
          `Saved mask "${saved.mask_filename}" (${saved.severity.severity_label}, ${saved.mask_stats.coverage_percent}% coverage).`
        );
        return saved;
      } catch (err) {
        setErrorMessage(err.message);
        return null;
      } finally {
        setLoading((s) => ({ ...s, save: false }));
      }
    },
    [activeImage, detectionResult, setErrorMessage, setSavedMasks, setSeverityReport, setStatusMessage]
  );

  return {
    activeImage,
    detectionResult,
    severityReport,
    savedMasks,
    samples,
    pipelineStatus,
    loading,
    statusMessage,
    errorMessage,
    setErrorMessage,
    setStatusMessage,
    uploadImage,
    loadSample,
    runDetection,
    reclassifySeverity,
    saveFinalMask,
  };
}
