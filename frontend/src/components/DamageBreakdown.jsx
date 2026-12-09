import React from 'react';
import {
  Box,
  Card,
  CardContent,
  Checkbox,
  Chip,
  FormControlLabel,
  FormGroup,
  Stack,
  Typography,
} from '@mui/material';

const DAMAGE_LABELS = {
  scratch: { label: 'Scratches', color: '#0288d1' },
  tear: { label: 'Tears', color: '#ed6c02' },
  hole: { label: 'Holes', color: '#9c27b0' },
  missing_section: { label: 'Missing Sections', color: '#c62828' },
  corruption_artifact: { label: 'Corruption Artifacts', color: '#2e7d32' },
};

export default function DamageBreakdown({
  detectionResult,
  selectedTypes,
  onToggleType,
}) {
  const breakdown = detectionResult?.breakdown_by_type || null;

  return (
    <Card variant="outlined">
      <CardContent>
        <Stack direction="row" justifyContent="space-between" alignItems="center" mb={1}>
          <Typography variant="subtitle1">Detected Damage Categories</Typography>
          {detectionResult && (
            <Chip
              size="small"
              label={detectionResult.is_ai_model ? 'Deep Learning' : 'OpenCV Heuristic'}
              color={detectionResult.is_ai_model ? 'primary' : 'default'}
              variant="outlined"
            />
          )}
        </Stack>

        <FormGroup>
          {Object.entries(DAMAGE_LABELS).map(([key, meta]) => {
            const info = breakdown?.[key];
            const checked = selectedTypes.includes(key);
            return (
              <Stack
                key={key}
                direction="row"
                alignItems="center"
                justifyContent="space-between"
                sx={{ py: 0.25 }}
              >
                <FormControlLabel
                  control={
                    <Checkbox
                      size="small"
                      checked={checked}
                      onChange={() => onToggleType(key)}
                    />
                  }
                  label={
                    <Stack direction="row" spacing={1} alignItems="center">
                      <Box
                        sx={{
                          width: 10,
                          height: 10,
                          borderRadius: '50%',
                          bgcolor: meta.color,
                        }}
                      />
                      <Typography variant="body2">{meta.label}</Typography>
                    </Stack>
                  }
                />
                {info ? (
                  <Typography variant="caption" color="text.secondary">
                    {info.region_count} · {info.coverage_percent.toFixed(2)}%
                  </Typography>
                ) : (
                  <Typography variant="caption" color="text.disabled">
                    —
                  </Typography>
                )}
              </Stack>
            );
          })}
        </FormGroup>

        {detectionResult?.heuristics_disclaimer && (
          <Typography variant="caption" color="text.secondary" display="block" mt={1}>
            {detectionResult.heuristics_disclaimer}
          </Typography>
        )}
      </CardContent>
    </Card>
  );
}
