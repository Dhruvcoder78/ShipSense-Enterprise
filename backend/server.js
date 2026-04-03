const express = require('express');
const cassandra = require('cassandra-driver');
const cors = require('cors');
const fs = require('fs');
const path = require('path');
const csvParser = require('csv-parser');

const app = express();
app.use(cors());

const client = new cassandra.Client({
  contactPoints: ['127.0.0.1'],
  localDataCenter: 'datacenter1',
  keyspace: 'shipsense'
});

app.get('/prediction/:orderId', async (req, res) => {
  const query = 'SELECT * FROM delay_predictions WHERE order_id = ?';
  try {
    const result = await client.execute(query, [req.params.orderId], { prepare: true });
    if (result.rowLength > 0) {
      res.json(result.first());
    } else {
      res.status(404).json({ error: "Order not found" });
    }
  } catch (err) {
    res.status(500).json({ error: err.message });
  }
});

// Analytics endpoint: build visualization aggregates from CSV in ../data
app.get('/api/analytics/from-csv', (req, res) => {
  const csvPath = path.join(__dirname, '..', 'data', 'DataCoSupplyChainDataset.csv');
  if (!fs.existsSync(csvPath)) {
    return res.status(404).json({ error: 'DataCoSupplyChainDataset.csv not found in data folder.' });
  }

  const regionTotals = {};
  const regionLate = {};
  const modeCounts = {};

  const buckets = [
    { label: '0–3', min: 0, max: 3 },
    { label: '4–6', min: 4, max: 6 },
    { label: '7–9', min: 7, max: 9 },
    { label: '10–14', min: 10, max: 14 },
    { label: '15+', min: 15, max: Infinity }
  ];
  const bucketSumsActual = new Array(buckets.length).fill(0);
  const bucketSumsScheduled = new Array(buckets.length).fill(0);
  const bucketCounts = new Array(buckets.length).fill(0);

  fs.createReadStream(csvPath)
    .pipe(csvParser())
    .on('data', (row) => {
      const region = row['Order Region'] || row['Region'] || 'Unknown';
      const deliveryStatus = String(row['Delivery Status'] || '').toLowerCase();
      const lateRiskRaw = row['Late_delivery_risk'];
      const lateRisk = lateRiskRaw !== undefined && lateRiskRaw !== null && lateRiskRaw !== '' ? Number(lateRiskRaw) : null;
      const mode = row['Shipping Mode'] || 'Unknown';

      const scheduled = Number(row['Days for shipment (scheduled)'] || row['Scheduled Days'] || row['days_scheduled']);
      const actual = Number(row['Days for shipping (real)'] || row['Actual Days'] || row['days_actual']);

      // Region stats
      if (!regionTotals[region]) {
        regionTotals[region] = 0;
        regionLate[region] = 0;
      }
      regionTotals[region] += 1;
      const isLate = deliveryStatus.includes('late') || (lateRisk !== null && !Number.isNaN(lateRisk) && lateRisk >= 1);
      if (isLate) {
        regionLate[region] += 1;
      }

      // Shipping mode counts
      modeCounts[mode] = (modeCounts[mode] || 0) + 1;

      // Scheduled vs actual buckets
      if (!Number.isNaN(scheduled) && !Number.isNaN(actual) && scheduled > 0 && actual > 0) {
        const idx = buckets.findIndex((b) => scheduled >= b.min && scheduled <= b.max);
        if (idx !== -1) {
          bucketSumsActual[idx] += actual;
          bucketSumsScheduled[idx] += scheduled;
          bucketCounts[idx] += 1;
        }
      }
    })
    .on('end', () => {
      const regionLabels = Object.keys(regionTotals);
      const regionRiskPercent = regionLabels.map((r) => {
        const total = regionTotals[r] || 1;
        const late = regionLate[r] || 0;
        return total > 0 ? late / total : 0;
      });

      const modeLabels = Object.keys(modeCounts);
      const modeValues = modeLabels.map((m) => modeCounts[m]);

      const scheduleLabels = buckets.map((b) => b.label);
      const avgActual = bucketSumsActual.map((sum, i) =>
        bucketCounts[i] ? sum / bucketCounts[i] : null
      );
      const avgScheduled = bucketSumsScheduled.map((sum, i) =>
        bucketCounts[i] ? sum / bucketCounts[i] : null
      );

      res.json({
        regionDelay: {
          labels: regionLabels,
          // keep as probabilities (0-1) so frontend can format
          values: regionRiskPercent
        },
        shippingMode: {
          labels: modeLabels,
          values: modeValues
        },
        scheduleVsActual: {
          labels: scheduleLabels,
          avgActual,
          avgScheduled
        }
      });
    })
    .on('error', (err) => {
      console.error('Error reading CSV for analytics', err);
      res.status(500).json({ error: 'Failed to read analytics data from CSV.' });
    });
});

app.listen(3000, () => console.log(`🚀 API LIVE at http://localhost:3000`));