import type { GardenLife } from '$lib/garden/ground';
import type { GardenSky } from '$lib/garden/weather';
import { apiGet } from './client';

/** The garden's weather now, by the server's clock. */
export const readGardenSky = () => apiGet<GardenSky>('/api/garden/sky');

/** What lives in the garden now, square by square, and its picture in the colours of the day or of the night. */
export const readGardenLife = (night: boolean) => apiGet<GardenLife>(`/api/garden/life?night=${night}`);
