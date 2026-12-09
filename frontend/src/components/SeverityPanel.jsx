import React from 'react';
import {
  Alert,
  Box,
  Card,
  CardContent,
  Chip,
  LinearProgress,
  Stack,
  Typography,
} from '@mui/material';
import AssessmentIcon from '@mui/icons-material/Assessment';

const SEVERITY_STYLE = {
  'Minor damage': { color: 'success', barColor: '#2e7d32' },
  'Moderate damage': { color: 'warning', barColor: '#ed6c02' },
  'Severe damage': { color: 'error', barColor: '#c62828' },
};

export default function SeverityPanel({ severity, loading }) {
  return (
    <Card variant="outlined">
      <CardContent>
        <Stack direction="row" justifyContent="space-between" alignItems="center" mb={1.5}>
          <Stack direction="row" spacing={1} alignItems="center">
            <AssessmentIcon color="primary" fontSize="small" />
            <Typography variant="subtitle1">3. Damage Severity Classification</Typography>
          </Stack>
          {severity && (
            <Chip
              label={severity.severity_label}
              color={SEVERITY_STYLE[severity.severity_label]?.color || 'default'}
              size="small"
              sx={{ fontWeight: 700 }}
            />
          )}
        </Stack>

        {loading && <LinearProgress sx={{ mb: 1.5 }} />}

        {!severity ? (
          <Typography variant="body2" color="text.secondary">
            Run auto-detection or draw a mask on the canvas to compute damage severity
            (Minor / Moderate / Severe).
          </Typography>
        ) : (
          <Stack spacing={1.25}>
            <Box>
              <Stack direction="row" justifyContent="space-between" mb={0.5}>
                <Typography variant="caption" color="text.secondary">
                  Weighted Severity Score
                </Typography>
                <Typography variant="caption" fontWeight={700}>
                  {Math.round(severity.severity_score * 100)} / 100
                </Typography>
              </Stack>
              <LinearProgress
                variant="determinate"
                value={Math.min(100, Math.round(severity.severity_score * 100))}
                sx={{
                  height: 8,
                  borderRadius: 4,
                  bgcolor: '#e9eeea',
                  '& .MuiLinearProgress-bar': {
                    bgcolor: SEVERITY_STYLE[severity.severity_label]?.barColor || '#1c6b50',
                  },
                }}
              />
            </Box>

            <Stack direction="row" spacing={2}>
              <Box flex={1} p={1} bgcolor="#f7faf8" borderRadius={1.5}>
                <Typography variant="caption" color="text.secondary" display="block">
                  Mask Coverage
                </Typography>
                <Typography variant="subtitle2" fontWeight={700}>
                  {severity.coverage_percent.toFixed(2)}%
                </Typography>
              </Box>
              <Box flex={1} p={1} bgcolor="#f7faf8" borderRadius={1.5}>
                <Typography variant="caption" color="text.secondary" display="block">
                  Largest Region
                </Typography>
                <Typography variant="subtitle2" fontWeight={700}>
                  {severity.largest_region_percent.toFixed(2)}%
                </Typography>
              </Box>
              <Box flex={1} p={1} bgcolor="#f7faf8" borderRadius={1.5}>
                <Typography variant="caption" color="text.secondary" display="block">
                  Regions
                </Typography>
                <Typography variant="subtitle2" fontWeight={700}>
                  {severity.region_count}
                </Typography>
              </Box>
            </Stack>

            <Typography variant="caption" color="text.secondary">
              {severity.rationale}
            </Typography>

            <Alert severity={severity.is_ai_model ? 'info' : 'warning'} sx={{ py: 0.5 }}>
              <Typography variant="caption">
                {severity.is_ai_model
                  ? `Learned AI classifier (${severity.classifier_method})`
                  : `Classical CV heuristic (${severity.classifier_method}) — not a trained neural classifier.`}
              </Typography>
            </Alert>
          </Stack>
        )}
      </CardContent>
    </Card>
  );
}
