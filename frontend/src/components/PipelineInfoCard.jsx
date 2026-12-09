import React from 'react';
import { Alert, Card, CardContent, Chip, Stack, Typography } from '@mui/material';
import PsychologyIcon from '@mui/icons-material/Psychology';

export default function PipelineInfoCard({ pipelineStatus }) {
  const aiLoaded = Boolean(pipelineStatus?.is_ai_model_loaded);

  return (
    <Card variant="outlined">
      <CardContent>
        <Stack direction="row" justifyContent="space-between" alignItems="center" mb={1}>
          <Stack direction="row" spacing={1} alignItems="center">
            <PsychologyIcon color="primary" fontSize="small" />
            <Typography variant="subtitle1">AI vs. CV Pipeline Architecture</Typography>
          </Stack>
          <Chip
            size="small"
            label={aiLoaded ? 'DL Model Active' : 'Classical CV Active'}
            color={aiLoaded ? 'success' : 'warning'}
          />
        </Stack>

        <Alert severity={aiLoaded ? 'success' : 'info'} sx={{ mb: 1 }}>
          <Typography variant="caption" display="block">
            <strong>Current detector:</strong>{' '}
            {pipelineStatus?.active_default_engine || 'opencv_multi_branch_heuristic_v1'}
          </Typography>
          <Typography variant="caption" display="block" mt={0.5}>
            {aiLoaded
              ? 'Trained segmentation weights loaded from ai_engine/model_weights/.'
              : 'Uses deterministic OpenCV thresholding, Canny/Sobel edges, and morphological top-hat/black-hat/closing heuristics. Drop an ONNX U-Net/SegFormer model at ai_engine/model_weights/damage_seg.onnx to activate DL inference.'}
          </Typography>
        </Alert>

        <Typography variant="caption" color="text.secondary">
          Phase 4 Task 1 (Edge Detection) is active; downstream structural propagation and Phase 5
          generative inpainting remain gated.
        </Typography>
      </CardContent>
    </Card>
  );
}
