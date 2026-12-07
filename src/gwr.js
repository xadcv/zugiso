// GWR building classes (GKLAS, eCH-0206), shortened English labels.
export const GKLAS = {
  1110: 'Single-family house', 1121: 'Two-family house', 1122: 'Apartment building',
  1130: 'Residential community', 1211: 'Hotel', 1212: 'Short-stay lodging', 1220: 'Office building',
  1230: 'Retail', 1231: 'Restaurant', 1241: 'Station / terminal', 1242: 'Car park',
  1251: 'Industrial building', 1252: 'Tank, silo, warehouse', 1261: 'Culture & leisure',
  1262: 'Museum / library', 1263: 'School / university', 1264: 'Hospital', 1265: 'Sports hall',
  1271: 'Farm building', 1272: 'Church / religious', 1273: 'Monument', 1274: 'Other building',
  1275: 'Collective housing', 1276: 'Livestock building', 1277: 'Crop building', 1278: 'Farm building',
}
export const klass = k => GKLAS[k] || (k ? `Class ${k}` : 'Structure')
